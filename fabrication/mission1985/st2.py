import blk; from blk import *; from draft import feat,blockmatch
from scipy.interpolate import RBFInterpolator; from scipy.spatial import cKDTree
def filt(m,minscore=0.25,ratio=1.25,k=8,tol=6.0):
    g=m[(m[:,4]>minscore)&(m[:,4]>ratio*m[:,5])]
    for _ in range(3):
        d,ii=cKDTree(g[:,:2]).query(g[:,:2],k=k+1); g=g[np.linalg.norm(g[:,2:4]-np.median(g[ii[:,1:],2:4],axis=1),axis=1)<tol]
    return g
def collect(cams,res=0.5,step=120,Tt=120,Sr=40,minscore=0.3):
    REF=np.load(W+'/ref99.npy'); gcps=[]; stats=[]
    for i,n in enumerate(NAMES):
        f=footprint(cams[i]); mn=np.maximum(np.floor(f.min(0)/10)*10-40,[X0,Y1-16384*RR]); mx=np.minimum(np.ceil(f.max(0)/10)*10+40,[X0+16384*RR,Y1])
        if (mx-mn).min()<400: stats.append((n,-1)); continue
        o,valid,nd=ortho(n,cams[i],(mn[0],mn[1],mx[0],mx[1]),res)
        rc=REF[int((Y1-mx[1])/RR):int((Y1-mn[1])/RR),int((mn[0]-X0)/RR):int((mx[0]-X0)/RR)]
        rc=cv2.resize(rc,(o.shape[1],o.shape[0]),interpolation=cv2.INTER_AREA)
        v=(valid&(cv2.erode((rc>0).astype(np.uint8),np.ones((7,7),np.uint8))>0)).astype(np.float32)
        m=blockmatch(o,rc,v,step,Tt,Sr)
        if len(m)==0: stats.append((n,0)); continue
        g=m[(m[:,4]>minscore)&(m[:,4]>1.2*m[:,5])&(np.abs(m[:,2])<Sr-2)&(np.abs(m[:,3])<Sr-2)]
        for x,y,dx,dy,s,s2 in g:
            GX=mn[0]+(x+0.5)*res; GY=mx[1]-(y+0.5)*res
            px=project(cams[i][None],np.array([[GX-ORG[0],GY-ORG[1],float(demz(GX,GY))]]))[0]
            TX=GX+dx*res; TY=GY-dy*res; gcps.append((n,px,np.array([TX,TY,float(demz(TX,TY))]),dx*res,-dy*res))
        stats.append((n,len(g)))
    d=np.array([[g[3],g[4]] for g in gcps]); print(stats); print('appuis',len(gcps),'decalage median',np.median(d,0),'p90',np.percentile(np.linalg.norm(d,axis=1),90),flush=True)
    return gcps
if __name__=='__main__':
    B=pickle.load(open(W+'/ba0.pkl','rb')); sol=B['sol']; idx=np.load(W+'/draft_idx.npy')
    g=filt(np.load(W+'/gcp_raw.npy')); print('appuis gardes',len(g))
    gx=X0+g[:,0]+0.5; gy=Y1-g[:,1]-0.5; tx=gx+g[:,2]; ty=gy-g[:,3]
    rbf=RBFInterpolator(np.c_[gx,gy],np.c_[g[:,2],-g[:,3]],kernel='thin_plate_spline',smoothing=len(g)*20.0)
    gcps=[]
    for X,Y,TX,TY,cx,cy in zip(gx,gy,tx,ty,g[:,0].astype(int),g[:,1].astype(int)):
        i=idx[cy,cx]; A=sol[i]; p=np.linalg.solve(A[:,:2],np.array([X,Y])-ORG[:2]-A[:,2])
        gcps.append((NAMES[i],p,np.array([TX,TY,float(demz(TX,TY))])))
    cams=[]
    for A in sol:
        gr=GRID@A[:,:2].T+A[:,2]+ORG[:2]; cams.append(cam_from_ground(gr+rbf(gr)))
    cams=np.array(cams); print('hauteur depart',np.round(cams[:,5]-88).astype(int).tolist()); zp=np.full(len(cams),np.median(cams[:,5]))
    out=run(cams,gcps=gcps,zprior=zp,zpw=5.0,stages=((60.,25),(10.,25),(3.,40)),gcp_w=0.3,gcp_hub=30.)
    print('hauteur sol',np.round(out['cams'][:,5]-88).astype(int).tolist())
    for k in range(3):
        G=collect(out['cams'],Sr=40 if k==0 else 16)
        cnt=np.bincount([IDX[g[0]] for g in G],minlength=NC); good=np.where(cnt>=15)[0]
        zc=out['cams'][:,5]; zp2=np.array([zc[good[np.argmin(np.abs(good-i))]] for i in range(NC)]); zw_=np.where(cnt>=15,0.02,5.0)
        out=run(out['cams'],gcps=[(a,b,c) for a,b,c,_,_ in G],zprior=zp2,zpw=zw_,stages=((10.,25),(3.,40)),gcp_w=0.3,gcp_hub=20.)
        print('ecart appuis m: mediane',np.median(out['gcp_err'])*0.107,'p90',np.percentile(out['gcp_err'],90)*0.107)
        print('hauteur sol',np.round(out['cams'][:,5]-88).astype(int).tolist(),flush=True)
    out['cnt']=cnt
    out['gcps']=G; pickle.dump(out,open(W+'/ba2.pkl','wb'))
    z=out['X'][:,2]; zd=demz(out['X'][:,0],out['X'][:,1]); print('Z liaisons - relief: mediane',np.median(z-zd)); print('hauteur sol',np.round(out['cams'][:,5]-88).astype(int).tolist())
