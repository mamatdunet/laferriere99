# bloc 1985 : affines conjointes -> cameras -> compensation
import sys,pickle; from com import *
from scipy.sparse import coo_matrix,csr_matrix,diags,lil_matrix,bsr_matrix
from scipy.optimize._numdiff import approx_derivative,group_columns
FPX=151.79/(230.0/10820); ORG=np.array([370250.,6632250.,0.])
K=np.array([[FPX,0,0],[0,FPX,0],[0,0,1.]])
T=pickle.load(open(W+'/ties.pkl','rb'))
NAMES=sorted(T['pts']); IDX={n:i for i,n in enumerate(NAMES)}; NC=len(NAMES)
CEN={n:np.array([(T['fr'][n][0]+T['fr'][n][1])/2,(T['fr'][n][2]+T['fr'][n][3])/2]) for n in NAMES}
PTS={n:T['pts'][n]-CEN[n] for n in NAMES}     # coordonnees centrees sur le cadre
HALF=5200.0
CORN=np.array([[-HALF,-HALF],[HALF,-HALF],[HALF,HALF],[-HALF,HALF]])
def affine_block(ws=1.0,iters=8,hub=4.0):
    rows=[(IDX[a],PTS[a][ia],IDX[b],PTS[b][ib]) for (a,b),(ia,ib) in T['pairs'].items()]
    I=np.concatenate([np.full(len(r[1]),r[0]) for r in rows]); J=np.concatenate([np.full(len(r[1]),r[2]) for r in rows])
    P=np.concatenate([r[1] for r in rows])/1000.; Q=np.concatenate([r[3] for r in rows])/1000.; n=len(I); w=np.ones(n)
    for it in range(iters):
        sols=[]
        for d in range(2):
            r=np.r_[np.repeat(np.arange(n),3),np.repeat(np.arange(n),3)]
            c=np.r_[(I[:,None]*3+np.arange(3)).ravel(),(J[:,None]*3+np.arange(3)).ravel()]
            v=np.r_[(np.c_[P,np.ones(n)]*w[:,None]).ravel(),(-np.c_[Q,np.ones(n)]*w[:,None]).ravel()]
            pr=[];pc=[];pv=[];prhs=[]; k=n
            for nm in NAMES:
                i=IDX[nm]; dst=np.array(FP[nm]['c'])[[6,0,2,4]]-ORG[:2]
                for q in range(4):
                    pr+=[k]*3; pc+=[i*3,i*3+1,i*3+2]; pv+=[CORN[q,0]/1000*ws,CORN[q,1]/1000*ws,ws]; prhs.append(dst[q,d]*ws); k+=1
            rhs=np.r_[np.zeros(n),prhs]
            A=coo_matrix((np.r_[v,pv],(np.r_[r,pr],np.r_[c,pc])),shape=(k,NC*3)).tocsr()
            sols.append(np.linalg.solve((A.T@A).toarray()+1e-9*np.eye(NC*3),A.T@rhs).reshape(NC,3))
        sol=np.stack(sols,1)
        gp=np.einsum('nij,nj->ni',sol[I],np.c_[P,np.ones(n)]); gq=np.einsum('nij,nj->ni',sol[J],np.c_[Q,np.ones(n)])
        e=np.linalg.norm(gp-gq,axis=1); w=np.where(e>hub,np.sqrt(hub/e),1.0)
        print(' affine it',it,'mediane m',round(float(np.median(e)),2),'p90',round(float(np.percentile(e,90)),2),flush=True)
    sol[:,:,:2]/=1000; return sol
GRID=np.stack(np.meshgrid(np.linspace(-HALF,HALF,5),np.linspace(-HALF,HALF,5)),-1).reshape(-1,2)
def cam_from_ground(gr):
    z=np.full(len(gr),float(demz(gr[:,0],gr[:,1]).mean()))
    ok,rv,tv=cv2.solvePnP(np.c_[gr-ORG[:2],z],GRID.copy(),K,None,flags=cv2.SOLVEPNP_ITERATIVE)
    Rm=cv2.Rodrigues(rv)[0]; C=-Rm.T@tv.ravel(); assert C[2]>300,C
    return np.r_[rv.ravel(),C]
def project(cam,X):
    th=np.linalg.norm(cam[:,:3],axis=1,keepdims=True)+1e-12; k=cam[:,:3]/th; d=X-cam[:,3:6]; c=np.cos(th); s=np.sin(th)
    xr=d*c+np.cross(k,d)*s+k*(np.sum(k*d,1,keepdims=True))*(1-c)
    return np.c_[FPX*xr[:,0]/xr[:,2],FPX*xr[:,1]/xr[:,2]]
def ground(cam,uv,it=4):
    """intersection rayon / relief ; uv centres, renvoie XY L93"""
    Rm=cv2.Rodrigues(cam[:3])[0]; ray=(np.c_[uv/FPX,np.ones(len(uv))])@Rm; z=np.full(len(uv),88.0)
    for _ in range(it):
        s=(z-cam[5])/ray[:,2]; P=cam[3:5]+s[:,None]*ray[:,:2]+ORG[:2]; z=demz(P[:,0],P[:,1])
    return P
def build_tracks(maxper=150,seed=0):
    rng=np.random.default_rng(seed); par={}
    def find(x):
        while par.setdefault(x,x)!=x: par[x]=par[par[x]]; x=par[x]
        return x
    for (a,b),(ia,ib) in T['pairs'].items():
        sel=rng.permutation(len(ia))[:maxper]
        for i,j in zip(ia[sel],ib[sel]): par[find((a,int(i)))]=find((b,int(j)))
    tr={}
    for x in list(par): tr.setdefault(find(x),[]).append(x)
    return [t for t in tr.values() if len(set(x[0] for x in t))==len(t) and len(t)>=2]
def run(cam0,gcps=None,zprior=None,zpw=0.5,gcp_w=0.3,gcp_hub=30.0,zw=0.3,huber=3.0,stages=None,verbose=1):
    import time; t0=time.time()
    cams=cam0.copy(); tracks=build_tracks(); ci=[];pi=[];uv=[]
    for t,tr in enumerate(tracks):
        for (n,k) in tr: ci.append(IDX[n]); pi.append(t); uv.append(PTS[n][k])
    ci=np.array(ci);pi=np.array(pi);uv=np.array(uv,float); nt=len(tracks); nc=NC
    X=np.zeros((nt,3)); cnt=np.zeros(nt)
    for c in range(nc):
        m=ci==c
        if m.any():
            g=ground(cams[c],uv[m]); X[pi[m],:2]+=g-ORG[:2]; cnt[pi[m]]+=1
    X[:,:2]/=cnt[:,None]; X[:,2]=demz(X[:,0]+ORG[0],X[:,1]+ORG[1])
    ng=0
    if gcps is not None:
        g_ci=np.array([IDX[g[0]] for g in gcps]); g_uv=np.array([g[1] for g in gcps],float); g_X=np.array([g[2] for g in gcps],float)-ORG; ng=len(gcps)
    def fun(p):
        cm=p[:nc*6].reshape(nc,6); Xp=p[nc*6:].reshape(nt,3)
        r=[(project(cm[ci],Xp[pi])-uv).ravel()]
        if ng: r.append(((project(cm[g_ci],g_X)-g_uv)*gcp_w).ravel())
        r.insert(-1 if False else len(r),(cm[:,5]-zp)*zpw)
        r.append((Xp[:,2]-demz(Xp[:,0]+ORG[0],Xp[:,1]+ORG[1]))*zw)
        return np.concatenate(r)
    zp=cams[:,5].copy() if zprior is None else zprior
    nti=len(ci)*2; m=nti+ng*2+nc+nt
    o=np.arange(len(ci)); rr=[];cc=[]
    for s in range(6): rr+=[2*o,2*o+1]; cc+=[ci*6+s,ci*6+s]
    for s in range(3): rr+=[2*o,2*o+1]; cc+=[nc*6+pi*3+s]*2
    if ng:
        o=np.arange(ng)
        for s in range(6): rr+=[nti+2*o,nti+2*o+1]; cc+=[g_ci*6+s]*2
    rr.append(nti+ng*2+np.arange(nc)); cc.append(np.arange(nc)*6+5)
    o=np.arange(nt)
    for s in range(3): rr.append(nti+ng*2+nc+o); cc.append(nc*6+o*3+s)
    rr=np.concatenate(rr);cc=np.concatenate(cc)
    As=csr_matrix((np.ones(len(rr),int),(rr,cc)),shape=(m,nc*6+nt*3)); groups=group_columns(As)
    def wts(r,fs):
        w=np.ones_like(r); e=np.abs(r[:nti]); w[:nti]=np.where(e>fs,np.sqrt(fs/np.maximum(e,1e-9)),1.0)
        if ng:
            fg=gcp_hub*gcp_w; e=np.abs(r[nti:nti+2*ng]); w[nti:nti+2*ng]=np.where(e>fg,np.sqrt(fg/np.maximum(e,1e-9)),1.0)
        fz=5.0*zw; e=np.abs(r[-nt:]); w[-nt:]=np.where(e>fz,np.sqrt(fz/np.maximum(e,1e-9)),1.0)
        return w
    p=np.r_[cams.ravel(),X.ravel()]; lam=1e-3
    r=fun(p); e_=np.linalg.norm(r[:nti].reshape(-1,2),axis=1)
    if verbose: print('traces',nt,'obs',len(ci),'appuis',ng,'depart: mediane',round(float(np.median(e_)),1),'p90',round(float(np.percentile(e_,90)),1),flush=True)
    for fs,nit in (stages or ((300.,25),(40.,25),(huber,50))):
        r=fun(p); w=wts(r,fs); cost=np.sum((w*r)**2)
        for it in range(nit):
            J=csr_matrix(approx_derivative(fun,p,rel_step=1e-6,f0=r,sparsity=(As,groups)))
            Jw=(diags(w)@J).tocsc(); Jc=Jw[:,:nc*6]; Jp=Jw[:,nc*6:]; rw=w*r
            gc=Jc.T@rw; gp=Jp.T@rw; Hcc=(Jc.T@Jc).toarray(); Hcp=(Jc.T@Jp).tocsr(); Hpp=(Jp.T@Jp).tocsr()
            B=np.zeros((nt,3,3))
            for i_ in range(3):
                for j_ in range(3): B[:,i_,j_]=np.asarray(Hpp[np.arange(nt)*3+i_,np.arange(nt)*3+j_]).ravel()
            ok_=False
            for _ in range(8):
                Bl=B.copy(); ii=np.arange(3); Bl[:,ii,ii]=Bl[:,ii,ii]*(1+lam)+1e-9
                Bis=bsr_matrix((np.linalg.inv(Bl),np.arange(nt),np.arange(nt+1)),shape=(nt*3,nt*3)).tocsr()
                T_=Hcp@Bis; Sm=Hcc+np.diag(lam*Hcc.diagonal()+1e-9)-(T_@Hcp.T).toarray()
                dc=np.linalg.solve(Sm,-gc+T_@gp); dp=Bis@(-gp-Hcp.T@dc)
                pn=p+np.r_[dc,dp]; rn=fun(pn); cn=np.sum((w*rn)**2)
                if np.isfinite(cn) and cn<cost: lam=max(lam/5,1e-7); ok_=True; break
                lam*=8
            if not ok_: break
            dec=(cost-cn)/cost; p=pn; r=rn; w=wts(r,fs); cost=np.sum((w*r)**2)
            if dec<1e-5: break
        e_=np.linalg.norm(r[:nti].reshape(-1,2),axis=1)
        if verbose: print(' etape',fs,'it',it,'mediane',round(float(np.median(e_)),2),'p90',round(float(np.percentile(e_,90)),2),round(time.time()-t0),'s',flush=True)
    cm=p[:nc*6].reshape(nc,6); Xp=p[nc*6:].reshape(nt,3)
    eg=np.linalg.norm(r[nti:nti+2*ng].reshape(-1,2),axis=1)/gcp_w if ng else None
    if ng and verbose: print(' appuis px: mediane',round(float(np.median(eg)),1),'p90',round(float(np.percentile(eg,90)),1),flush=True)
    return dict(cams=cm,X=Xp+ORG,ci=ci,pi=pi,uv=uv,tie_err=e_,gcp_err=eg)
def ortho(n,cam,bbox,res,img=None,scale=1/S,interp=cv2.INTER_LINEAR,margin=150):
    x0,y0,x1,y1=bbox; Wd=int(round((x1-x0)/res)); Hd=int(round((y1-y0)/res)); step=8; gw=Wd//step+2; gh=Hd//step+2
    GX,GY=np.meshgrid(x0+(np.arange(gw)*step+0.5)*res,y1-(np.arange(gh)*step+0.5)*res); Z=demz(GX.ravel(),GY.ravel())
    uv=project(np.tile(cam,(GX.size,1)),np.c_[GX.ravel()-ORG[0],GY.ravel()-ORG[1],Z]).reshape(gh,gw,2).astype(np.float32)
    M=np.float32([[step,0,0],[0,step,0]])
    mx=cv2.warpAffine(uv[:,:,0],M,(Wd,Hd),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); my=cv2.warpAffine(uv[:,:,1],M,(Wd,Hd),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    fr=T['fr'][n]; hw=(fr[1]-fr[0])/2-margin; hh=(fr[3]-fr[2])/2-margin
    valid=(np.abs(mx)<hw)&(np.abs(my)<hh); nd=np.hypot(mx,my)
    if img is None: img=small(n)
    o=cv2.remap(img,((mx+CEN[n][0])*scale+(scale-1)*0.5).astype(np.float32),((my+CEN[n][1])*scale+(scale-1)*0.5).astype(np.float32),interp,borderMode=cv2.BORDER_CONSTANT)
    return o,valid,nd
def footprint(cam):
    return ground(cam,np.array([[-HALF,-HALF],[HALF,-HALF],[HALF,HALF],[-HALF,HALF]]))
if __name__=='__main__':
    fr=np.array([T['fr'][n] for n in NAMES]); print('cadres: largeur',np.ptp(fr[:,1]-fr[:,0]),fr[:,1].mean()-fr[:,0].mean(),'hauteur',fr[:,3].mean()-fr[:,2].mean(),'centres',fr[:,:2].mean(1).std(),fr[:,2:].mean(1).std())
    sol=affine_block()
    print('echelle m/px',np.round(np.sqrt(np.abs(np.linalg.det(sol[:,:,:2]))),4))
    cams=np.array([cam_from_ground(GRID@A[:,:2].T+A[:,2]+ORG[:2]) for A in sol])
    out=run(cams,stages=((40.,30),(3.,50)))
    pickle.dump(dict(sol=sol,cams0=cams,**out),open(W+'/ba0.pkl','wb'))
    print('altitudes',np.round(out['cams'][:,5]).astype(int).tolist())
