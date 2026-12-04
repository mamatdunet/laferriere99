import cv2, numpy as np, json, sys, pickle
cv2.setNumThreads(2)
fp=json.load(open('fp.json')); R=json.load(open('ref.json'))
ref=cv2.cvtColor(cv2.imread('ref_rgb.png'),cv2.COLOR_BGR2GRAY)
clahe=cv2.createCLAHE(2.0,(8,8))
sift=cv2.SIFT_create(nfeatures=20000,contrastThreshold=0.02)
S=0.65  # small(0.325m) -> 0.5 m
out={}
for n in sorted(fp, key=int):
    im=cv2.imread(f'small/{n}.png',0); h,w=im.shape
    mask=np.zeros((h,w),np.uint8); mask[int(.11*h):int(.945*h), int(.045*w):int(.94*w)]=255
    ims=cv2.resize(im,None,fx=S,fy=S,interpolation=cv2.INTER_AREA); ms=cv2.resize(mask,(ims.shape[1],ims.shape[0]),interpolation=cv2.INTER_NEAREST)
    k1,d1=sift.detectAndCompute(clahe.apply(ims),ms)
    a=np.array(fp[n]); mn=a.min(0)-150; mx=a.max(0)+150
    c0=int((mn[0]-R['x0'])/R['res']); c1=int((mx[0]-R['x0'])/R['res']); r0=int((R['y1']-mx[1])/R['res']); r1=int((R['y1']-mn[1])/R['res'])
    crop=clahe.apply(ref[r0:r1,c0:c1])
    k2,d2=sift.detectAndCompute(crop,None)
    def rs(d): d=d/ (d.sum(1,keepdims=True)+1e-7); return np.sqrt(d)
    d1=rs(d1); d2=rs(d2)
    bf=cv2.BFMatcher(cv2.NORM_L2)
    m=bf.knnMatch(d1.astype(np.float32),d2.astype(np.float32),k=2)
    good=[x for x,y in m if x.distance<0.8*y.distance]
    p1=np.float32([k1[g.queryIdx].pt for g in good])/S*4   # original-pixel coords
    p2=np.float32([k2[g.trainIdx].pt for g in good])
    XY=np.c_[R['x0']+(p2[:,0]+c0)*R['res'], R['y1']-(p2[:,1]+r0)*R['res']]
    cen=XY.mean(0) if len(XY) else np.zeros(2)
    ni=0; rms=-1; Hm=None; inl=None
    if len(good)>=8:
        Hm,inl=cv2.findHomography(p1,(XY-a.mean(0)).astype(np.float32),cv2.RANSAC,3.0,maxIters=20000,confidence=0.999)
        if Hm is not None:
            inl=inl.ravel().astype(bool); ni=int(inl.sum())
    out[n]=dict(p1=p1,XY=XY,inl=inl,H=Hm,c=a.mean(0))
    print(n,len(k1),len(k2),len(good),ni,flush=True)
pickle.dump(out,open('match.pkl','wb'))
