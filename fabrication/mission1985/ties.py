import sys,pickle; from com import *
from multiprocessing import Pool
ns=[n for n in range(13,63) if os.path.exists(W+'/src/%d.tif'%n)]
def feat(n):
    im=small(n); x0,x1,y0,y1=frame(im); m=np.zeros_like(im); m[y0+25:y1-25,x0+25:x1-25]=255
    k,d=cv2.SIFT_create(nfeatures=25000,contrastThreshold=0.02).detectAndCompute(im,m)
    return n,np.float32([p.pt for p in k])*S,d,[x0*S,x1*S,y0*S,y1*S]
def poly_overlap(a,b):
    A=cv2.convexHull(np.float32(FP[a]['c'])-np.float32([370000,6632000])); B=cv2.convexHull(np.float32(FP[b]['c'])-np.float32([370000,6632000]))
    r,_=cv2.intersectConvexConvex(A,B); return r/cv2.contourArea(A)
F={}
def match(ab):
    a,b=ab; fl=cv2.FlannBasedMatcher(dict(algorithm=1,trees=6),dict(checks=64))
    mm=[x for x,y in fl.knnMatch(F[a][1],F[b][1],k=2) if x.distance<0.75*y.distance]
    if len(mm)<30: return ab,None
    ia=np.array([x.queryIdx for x in mm]); ib=np.array([x.trainIdx for x in mm])
    Fm,ok=cv2.findFundamentalMat(F[a][0][ia],F[b][0][ib],cv2.USAC_MAGSAC,2.0*S/3.2,0.999,20000)
    if ok is None: return ab,None
    ok=ok.ravel()>0
    return ab,(ia[ok],ib[ok])
if __name__=='__main__':
    with Pool(4) as p:
        for n,pt,d,fr in p.imap_unordered(feat,ns): F[n]=(pt,d,fr)
    print('feat',len(F),flush=True)
    pairs=[(a,b) for i,a in enumerate(ns) for b in ns[i+1:] if poly_overlap(a,b)>0.08]
    print('paires',len(pairs),flush=True)
    T=dict(pts={n:F[n][0] for n in ns},fr={n:F[n][2] for n in ns},pairs={})
    with Pool(4) as p:
        for ab,r in p.imap_unordered(match,pairs):
            if r is not None and len(r[0])>=25: T['pairs'][ab]=r
            print(ab,None if r is None else len(r[0]),flush=True)
    pickle.dump(T,open(W+'/ties.pkl','wb')); print('ok',len(T['pairs']),sum(len(v[0]) for v in T['pairs'].values()))
