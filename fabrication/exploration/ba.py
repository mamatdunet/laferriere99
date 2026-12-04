import sys; sys.path.insert(0,'/home/claude/work')
from common import *
import pickle
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.interpolate import RegularGridInterpolator
FPX=153.37/0.02117; CX=(FX0+FX1)/2; CY=(FY0+FY1)/2
K=np.array([[FPX,0,CX],[0,FPX,CY],[0,0,1.]])
ORG=np.array([370250.,6632250.,0.])
dem=np.load('/home/claude/work/dem.npy')
_di=RegularGridInterpolator((np.arange(dem.shape[0]),np.arange(dem.shape[1])),dem,bounds_error=False,fill_value=float(dem.mean()))
def demz(X,Y):
    return _di(np.c_[(R['y1']-np.asarray(Y))/5.0-0.5,(np.asarray(X)-R['x0'])/5.0-0.5])
def rod(r):
    th=np.linalg.norm(r,axis=1,keepdims=True)+1e-12; k=r/th
    return th,k
def project(cam,X):
    """cam: (n,6) rvec,C ; X (n,3) local coords"""
    th,k=rod(cam[:,:3]); d=X-cam[:,3:6]
    c=np.cos(th); s=np.sin(th)
    xr=d*c+np.cross(k,d)*s+k*(np.sum(k*d,1,keepdims=True))*(1-c)
    return np.c_[CX+FPX*xr[:,0]/xr[:,2], CY+FPX*xr[:,1]/xr[:,2]]
def init_cam(n):
    a=fp[n][[2,4,6,0]]; obj=np.c_[a,np.full(4,demz(a[:,0],a[:,1]).mean())]-ORG
    ok,rv,tv=cv2.solvePnP(obj.astype(np.float64),CORN.astype(np.float64),K,None,flags=cv2.SOLVEPNP_ITERATIVE)
    Rm=cv2.Rodrigues(rv)[0]; C=-Rm.T@tv.ravel(); assert C[2]>300
    return np.r_[rv.ravel(),C]
def build_tracks(T,maxper=120,seed=0):
    rng=np.random.default_rng(seed); par={}
    def find(x):
        while par.setdefault(x,x)!=x:
            par[x]=par[par[x]]; x=par[x]
        return x
    for (a,b),(ia,ib) in T['pairs'].items():
        sel=rng.permutation(len(ia))[:maxper]
        for i,j in zip(ia[sel],ib[sel]): par[find((a,int(i)))]=find((b,int(j)))
    tr={}
    for x in list(par): tr.setdefault(find(x),[]).append(x)
    out=[]
    for t in tr.values():
        ims=[x[0] for x in t]
        if len(set(ims))==len(ims) and len(t)>=2: out.append(t)
    return out
def run(gcps=None,cam0=None,prior_w=0.02,gcp_w=1.0,huber=3.0,verbose=1,zw=0.3,zprior_w=1.0,stages=None):
    T=pickle.load(open('/home/claude/work/ties.pkl','rb'))
    names=sorted(fp); idx={n:i for i,n in enumerate(names)}
    cams=np.array([init_cam(n) for n in names]) if cam0 is None else cam0.copy()
    cprior=(np.array([init_cam(n) for n in names]) if cam0 is None else cam0)[:,3:6].copy()
    tracks=build_tracks(T)
    ci=[];pi=[];uv=[]
    for t,tr in enumerate(tracks):
        for (n,k) in tr: ci.append(idx[n]); pi.append(t); uv.append(T['pts'][n][k])
    ci=np.array(ci); pi=np.array(pi); uv=np.array(uv,float)
    # init 3D: ray of first obs on ground plane
    X=np.zeros((len(tracks),3)); first={}
    for o,(c,p) in enumerate(zip(ci,pi)): first.setdefault(p,o)
    for p,o in first.items():
        c=cams[ci[o]]; Rm=cv2.Rodrigues(c[:3])[0]; ray=Rm.T@np.linalg.inv(K)@np.r_[uv[o],1]
        z0=85.0
        for _ in range(3):
            s=(z0-c[5])/ray[2]; P=c[3:6]+s*ray; z0=float(demz(P[0]+ORG[0],P[1]+ORG[1])[0])
        X[p]=P
    nc=len(names); nt=len(tracks)
    g_ci=g_uv=g_X=None; ng=0
    if gcps is not None:
        g_ci=np.array([idx[g[0]] for g in gcps]); g_uv=np.array([g[1] for g in gcps],float); g_X=np.array([g[2] for g in gcps],float)-ORG; ng=len(gcps)
    def fun(p):
        cm=p[:nc*6].reshape(nc,6); Xp=p[nc*6:].reshape(nt,3)
        r=[(project(cm[ci],Xp[pi])-uv).ravel()]
        if ng: r.append(((project(cm[g_ci],g_X)-g_uv)*gcp_w).ravel())
        r.append(((cm[:,3:6]-cprior)*np.array([prior_w,prior_w,zprior_w])).ravel())
        r.append((Xp[:,2]-demz(Xp[:,0]+ORG[0],Xp[:,1]+ORG[1]))*zw)
        return np.concatenate(r)
    m=len(ci)*2+ng*2+nc*3+nt
    A=lil_matrix((m,nc*6+nt*3),dtype=int)
    o=np.arange(len(ci))
    for s in range(6): A[2*o,ci*6+s]=1; A[2*o+1,ci*6+s]=1
    for s in range(3): A[2*o,nc*6+pi*3+s]=1; A[2*o+1,nc*6+pi*3+s]=1
    b=len(ci)*2
    if ng:
        o=np.arange(ng)
        for s in range(6): A[b+2*o,g_ci*6+s]=1; A[b+2*o+1,g_ci*6+s]=1
        b+=ng*2
    for i in range(nc):
        for s in range(3): A[b+i*3+s,i*6+3+s]=1
    b+=nc*3
    o=np.arange(nt)
    for s_ in range(3): A[b+o,nc*6+o*3+s_]=1
    p0=np.r_[cams.ravel(),X.ravel()]
    r0=fun(p0); 
    if verbose: print('tracks',nt,'obs',len(ci),'gcp',ng,'init rms px',np.sqrt(np.mean(r0[:len(ci)*2]**2)),flush=True)
    import time; t0=time.time()
    from scipy.optimize._numdiff import approx_derivative, group_columns
    from scipy.sparse import csr_matrix, diags
    from scipy.sparse.linalg import spsolve
    As=csr_matrix(A); groups=group_columns(As)
    nrep=len(ci)*2+ng*2   # robustified residuals
    nti=len(ci)*2
    def wts(r,fs):
        w=np.ones_like(r)
        e=np.abs(r[:nti]); w[:nti]=np.where(e>fs,np.sqrt(fs/np.maximum(e,1e-9)),1.0)
        if ng:
            fg=45.0*gcp_w; e=np.abs(r[nti:nrep]); w[nti:nrep]=np.where(e>fg,np.sqrt(fg/np.maximum(e,1e-9)),1.0)
        fz=5.0*zw; e=np.abs(r[-nt:]); w[-nt:]=np.where(e>fz,np.sqrt(fz/np.maximum(e,1e-9)),1.0)
        return w
    p=p0.copy(); lam=1e-3
    for fs,nit in (stages or ((300.,30),(40.,30),(huber,60))):
        r=fun(p); w=wts(r,fs); cost=np.sum((w*r)**2)
        for it in range(nit):
            J=csr_matrix(approx_derivative(fun,p,rel_step=1e-6,f0=r,sparsity=(As,groups)))
            Jw=(diags(w)@J).tocsc(); Jc=Jw[:,:nc*6]; Jp=Jw[:,nc*6:]; rw=w*r
            gc=Jc.T@rw; gp=Jp.T@rw
            Hcc=(Jc.T@Jc).toarray(); Hcp=(Jc.T@Jp).tocsr(); Hpp=(Jp.T@Jp).tocsr()
            B=np.zeros((nt,3,3))
            for i_ in range(3):
                for j_ in range(3): B[:,i_,j_]=np.asarray(Hpp[np.arange(nt)*3+i_,np.arange(nt)*3+j_]).ravel()
            ok_=False
            for _ in range(8):
                Bl=B.copy(); ii=np.arange(3); Bl[:,ii,ii]=Bl[:,ii,ii]*(1+lam)+1e-9
                Bi=np.linalg.inv(Bl)
                from scipy.sparse import bsr_matrix
                Bis=bsr_matrix((Bi,np.arange(nt),np.arange(nt+1)),shape=(nt*3,nt*3)).tocsr()
                T_=Hcp@Bis
                S=Hcc+np.diag(lam*Hcc.diagonal()+1e-9)-(T_@Hcp.T).toarray()
                dc=np.linalg.solve(S,-gc+T_@gp)
                dp=Bis@(-gp-Hcp.T@dc)
                pn=p+np.r_[dc,dp]; rn=fun(pn); cn=np.sum((w*rn)**2)
                if np.isfinite(cn) and cn<cost: lam=max(lam/5,1e-7); ok_=True; break
                lam*=8
            if not ok_: break
            if verbose>2: print('   it',it,'cost',cost,'->',cn,'lam',lam,round(time.time()-t0,1),flush=True)
            dec=(cost-cn)/cost
            p=pn; r=rn; w=wts(r,fs); cost=np.sum((w*r)**2)
            if dec<1e-5: break
        e_=np.linalg.norm(r[:len(ci)*2].reshape(-1,2),axis=1)
        if verbose: print(' stage',fs,'it',it,'median',round(float(np.median(e_)),2),'p90',round(float(np.percentile(e_,90)),2),round(time.time()-t0),'s',flush=True)
    class _R: pass
    res=_R(); res.x=p; res.fun=r
    r=res.fun; rt=r[:len(ci)*2].reshape(-1,2); e=np.linalg.norm(rt,axis=1)
    if verbose: print('final tie: median',np.median(e),'p90',np.percentile(e,90),'frac>5px',np.mean(e>5),flush=True)
    if ng:
        rg=r[len(ci)*2:len(ci)*2+ng*2].reshape(-1,2)/gcp_w; eg=np.linalg.norm(rg,axis=1)
        if verbose: print('final gcp px: median',np.median(eg),'p90',np.percentile(eg,90),flush=True)
    else: eg=None
    cm=res.x[:nc*6].reshape(nc,6); Xp=res.x[nc*6:].reshape(nt,3)
    return dict(names=names,cams=cm,X=Xp+ORG,ci=ci,pi=pi,uv=uv,tie_err=e,gcp_err=eg)
if __name__=='__main__':
    out=run(verbose=2)
    pickle.dump(out,open('/home/claude/work/ba0.pkl','wb'))
    c=out['cams']; print(np.round(c[:,3:6],0)[:5]); print('Z range',c[:,5].min(),c[:,5].max())
    z=out['X'][:,2]; zd=demz(out['X'][:,0],out['X'][:,1]); print('tie Z - DEM: median',np.median(z-zd),'std',np.std(z-zd))
