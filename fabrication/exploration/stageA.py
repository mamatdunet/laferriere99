import sys; sys.path.insert(0,'/home/claude/work')
import ba; from ba import *
def affine_block(ws=0.03,iters=6,hub=4.0):
    T=pickle.load(open('/home/claude/work/ties.pkl','rb'))
    names=sorted(fp); idx={n:i for i,n in enumerate(names)}; nc=len(names)
    rows=[]  # (i,pi,j,pj)
    for (a,b),(ia,ib) in T['pairs'].items():
        for u,v in zip(T['pts'][a][ia],T['pts'][b][ib]): rows.append((idx[a],u,idx[b],v))
    I=np.array([r[0] for r in rows]); Jx=np.array([r[2] for r in rows])
    P=np.array([r[1] for r in rows],float)/1000; Q=np.array([r[3] for r in rows],float)/1000
    n=len(rows); w=np.ones(n)
    cor=CORN.astype(float)/1000
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    sol=None
    for it in range(iters):
        sols=[]
        for d in range(2):   # X and Y independent: params per image (a,b,c): val=a*px+b*py+c
            r=np.r_[np.repeat(np.arange(n),3),np.repeat(np.arange(n),3)]
            c=np.r_[(I[:,None]*3+np.arange(3)).ravel(),(Jx[:,None]*3+np.arange(3)).ravel()]
            v=np.r_[(np.c_[P,np.ones(n)]*w[:,None]).ravel(),(-np.c_[Q,np.ones(n)]*w[:,None]).ravel()]
            rhs=np.zeros(n)
            pr=[];pc=[];pv=[];prhs=[]
            k=n
            for nm in names:
                i=idx[nm]; dst=fp[nm][[2,4,6,0]]-ORG[:2]
                for q in range(4):
                    pr+= [k]*3; pc+=[i*3,i*3+1,i*3+2]; pv+=[cor[q,0]*ws,cor[q,1]*ws,ws]; prhs.append(dst[q,d]*ws); k+=1
            A=coo_matrix((np.r_[v,pv],(np.r_[r,pr],np.r_[c,pc])),shape=(k,nc*3)).tocsr()
            bvec=np.r_[rhs,prhs]
            x=np.linalg.solve((A.T@A).toarray(),A.T@bvec); sols.append(x.reshape(nc,3))
        sol=np.stack(sols,1)   # nc,2,3
        gp=np.einsum('nij,nj->ni',sol[I],np.c_[P,np.ones(n)]); gq=np.einsum('nij,nj->ni',sol[Jx],np.c_[Q,np.ones(n)])
        e=np.linalg.norm(gp-gq,axis=1); w=np.where(e>hub,np.sqrt(hub/e),1.0)
        print(' affine it',it,'median m',round(float(np.median(e)),2),'p90',round(float(np.percentile(e,90)),2),flush=True)
    sol[:,:,:2]/=1000
    return names,sol
def cams_from_affine(sol):
    cams=[]
    gx,gy=np.meshgrid(np.linspace(FX0,FX1,5),np.linspace(FY0,FY1,5)); px=np.c_[gx.ravel(),gy.ravel()]
    for A in sol:
        g=px@A[:,:2].T+A[:,2]; z=np.full(len(g),demz(g[:,0]+ORG[0],g[:,1]+ORG[1]).mean())
        ok,rv,tv=cv2.solvePnP(np.c_[g,z],px,K,None,flags=cv2.SOLVEPNP_ITERATIVE)
        Rm=cv2.Rodrigues(rv)[0]; C=-Rm.T@tv.ravel(); assert C[2]>300,C
        cams.append(np.r_[rv.ravel(),C])
    return np.array(cams)
if __name__=='__main__':
    names,sol=affine_block(ws=float(sys.argv[1]))
    L=sol[:,:,:2]; print("scale m/px",np.round(np.sqrt(np.abs(np.linalg.det(L))),4)[:12])
    cams=cams_from_affine(sol)
    print(np.round(cams[:5,3:6]),cams[:,5].min(),cams[:,5].max())
    pickle.dump(dict(names=names,sol=sol,cams=cams),open('/home/claude/work/stageA.pkl','wb'))
    out=ba.run(cam0=cams,verbose=1,stages=((40.,30),(3.,60)))
    pickle.dump(out,open('/home/claude/work/ba0.pkl','wb'))
    c=out['cams']; print(np.round(c[:5,3:6])); print('Z range',c[:,5].min(),c[:,5].max())
    z=out['X'][:,2]; zd=demz(out['X'][:,0],out['X'][:,1]); print('tie Z - DEM: median',np.median(z-zd),'std',np.std(z-zd),'mad',np.median(np.abs(z-zd-np.median(z-zd))))
