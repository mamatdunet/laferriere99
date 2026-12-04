import sys; sys.path.insert(0,'/home/claude/work')
import ba; from ba import *
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
def filt(m,minscore=0.25,ratio=1.25,k=8,tol=6.0):
    g=m[(m[:,4]>minscore)&(m[:,4]>ratio*m[:,5])]
    for _ in range(3):
        t=cKDTree(g[:,:2]); d,ii=t.query(g[:,:2],k=k+1)
        med=np.median(g[ii[:,1:],2:4],axis=1); ok=np.linalg.norm(g[:,2:4]-med,axis=1)<tol
        g=g[ok]
    return g
if __name__=='__main__':
    S=pickle.load(open('stageA.pkl','rb')); names=S['names']; sol=S['sol']
    m=np.load('gcp_raw.npy'); g=filt(m); print('gcp kept',len(g))
    idx=np.load('draft_idx.npy')
    # draft raster px -> L93 (1 m, origin R x0,y1), pixel centers
    gx=R['x0']+g[:,0]+0.5; gy=R['y1']-g[:,1]-0.5
    tx=gx+g[:,2]; ty=gy-g[:,3]
    rbf=RBFInterpolator(np.c_[gx,gy],np.c_[g[:,2],-g[:,3]],kernel='thin_plate_spline',smoothing=len(g)*20.0)
    gcps=[]
    for X,Y,TX,TY,cx,cy in zip(gx,gy,tx,ty,g[:,0].astype(int),g[:,1].astype(int)):
        i=idx[cy,cx]; A=sol[i]
        p=np.linalg.solve(A[:,:2],np.array([X,Y])-ORG[:2]-A[:,2])
        gcps.append((names[i],p,np.array([TX,TY,float(demz(TX,TY)[0])])))
    # init cams from corrected affine grid
    cams=[]
    qx,qy=np.meshgrid(np.linspace(FX0,FX1,5),np.linspace(FY0,FY1,5)); px=np.c_[qx.ravel(),qy.ravel()]
    for A in sol:
        gr=px@A[:,:2].T+A[:,2]+ORG[:2]; gr=gr+rbf(gr)
        z=np.full(len(gr),demz(gr[:,0],gr[:,1]).mean())
        ok,rv,tv=cv2.solvePnP(np.c_[gr-ORG[:2],z],px,K,None,flags=cv2.SOLVEPNP_ITERATIVE)
        Rm=cv2.Rodrigues(rv)[0]; C=-Rm.T@tv.ravel(); assert C[2]>300
        pr=cv2.projectPoints(np.c_[gr-ORG[:2],z],rv,tv,K,None)[0].reshape(-1,2)
        cams.append(np.r_[rv.ravel(),C,np.abs(pr-px).max()])
    cams=np.array(cams); print('pnp misfit px max per cam: median',np.median(cams[:,6]),'max',cams[:,6].max())
    cams=cams[:,:6]
    out=ba.run(gcps=gcps,cam0=cams,verbose=1,stages=((60.,25),(10.,25),(3.,50)),prior_w=0.0,zprior_w=0.0,gcp_w=float(sys.argv[1]),zw=float(sys.argv[2]))
    out['gcps']=gcps
    pickle.dump(out,open('ba1.pkl','wb'))
    c=out['cams']; print('H above 85:',np.round(c[:,5]-85)[:40])
    z=out['X'][:,2]; zd=demz(out['X'][:,0],out['X'][:,1]); print('tie Z - DEM: median',np.median(z-zd),'mad',np.median(np.abs(z-zd-np.median(z-zd))))
    print('gcp err m (px*0.088): median',np.median(out['gcp_err'])*0.088,'p90',np.percentile(out['gcp_err'],90)*0.088)
