import sys; sys.path.insert(0,'/home/claude/work')
from common import *
import pickle
S=pickle.load(open('stageA.pkl','rb')); ORG=np.array([370250.,6632250.])
res=1.0; x0,y1=R['x0'],R['y1']; W=int((R['x1']-x0)/res); H=int((y1-R['y0'])/res)
acc=np.zeros((H,W),np.float32); wsum=np.zeros((H,W),np.float32); best=np.full((H,W),-1,np.int16)
for i,n in enumerate(S['names']):
    A=S['sol'][i]; im=cv2.imread(f'small/{n}.png',0); h,w=im.shape
    # small px -> orig px -> ground -> raster
    M=np.array([[A[0,0]*4,A[0,1]*4,A[0,2]+ORG[0]],[A[1,0]*4,A[1,1]*4,A[1,2]+ORG[1]]])
    G=np.array([[1/res,0,-x0/res],[0,-1/res,y1/res]])
    M2=G[:,:2]@M; M2[:,2]+=G[:,2]
    o=cv2.warpAffine(im,M2,(W,H),flags=cv2.INTER_AREA)
    # weight: distance to frame edge
    wt=np.zeros((h,w),np.float32); m=photo_mask(h,w); wt=cv2.distanceTransform(m,cv2.DIST_L2,3)
    wo=cv2.warpAffine(wt,M2,(W,H),flags=cv2.INTER_LINEAR)
    upd=wo>wsum; acc[upd]=o[upd]; wsum[upd]=wo[upd]; best[upd]=i
cv2.imwrite('draft.png',acc.astype(np.uint8)); np.save('draft_idx.npy',best)
ref=cv2.cvtColor(cv2.imread('ref_rgb.png'),cv2.COLOR_BGR2GRAY); ref1=cv2.resize(ref,(W,H),interpolation=cv2.INTER_AREA); cv2.imwrite('ref1m.png',ref1)
ys,xs=np.where(best>=0); print(xs.min(),xs.max(),ys.min(),ys.max())
c=(slice(ys.min(),ys.max()),slice(xs.min(),xs.max()))
cv2.imwrite('draft_prev.jpg',cv2.resize(acc[c].astype(np.uint8),None,fx=0.25,fy=0.25,interpolation=cv2.INTER_AREA))
cv2.imwrite('ref_prev2.jpg',cv2.resize(ref1[c],None,fx=0.25,fy=0.25,interpolation=cv2.INTER_AREA))
