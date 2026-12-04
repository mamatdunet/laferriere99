import sys; sys.path.insert(0,'/home/claude/work')
from common import *
from scipy.spatial import cKDTree
clahe=cv2.createCLAHE(2.0,(8,8))
sift=cv2.SIFT_create(nfeatures=30000,contrastThreshold=0.015)
def rootsift(d): d=d/(d.sum(1,keepdims=True)+1e-7); return np.sqrt(d)
def feats(img,mask=None):
    k,d=sift.detectAndCompute(clahe.apply(img),mask)
    return np.float32([q.pt for q in k]),np.float32([q.angle for q in k]),np.float32([q.size for q in k]),rootsift(d)
def guided(pa,aa,sa,da,pb,ab,sb,db,radius,ratio=0.85,dang=25):
    t=cKDTree(pb); nb=t.query_ball_point(pa,radius)
    res=[]
    for i,c in enumerate(nb):
        if len(c)<2: continue
        c=np.array(c)
        ok=(np.abs((ab[c]-aa[i]+180)%360-180)<dang)&(sb[c]/sa[i]>0.6)&(sb[c]/sa[i]<1.6)
        c=c[ok]
        if len(c)<2: continue
        dd=np.linalg.norm(db[c]-da[i],axis=1); o=np.argsort(dd)[:2]
        if dd[o[0]]<ratio*dd[o[1]]: res.append((i,c[o[0]],dd[o[0]]))
    return res
if __name__=='__main__':
    ref=cv2.cvtColor(cv2.imread('ref_rgb.png'),cv2.COLOR_BGR2GRAY)
    for n in (8481,8493,8505):
        H,c=init_H(n); a=fp[n]; bbox=(*(np.floor(a.min(0))-250),*(np.ceil(a.max(0))+250))
        o,m=warp_small(n,H,c,bbox,0.5); rc=ref_crop(ref,bbox)
        m=cv2.erode(m,np.ones((15,15),np.uint8))
        fa=feats(o,m); fb=feats(rc)
        g=guided(*fa,*fb,radius=500)
        p1=np.float32([fa[0][i] for i,j,d in g]); p2=np.float32([fb[0][j] for i,j,d in g])
        Hm,inl=cv2.findHomography(p1,p2,cv2.RANSAC,4.0,maxIters=50000,confidence=0.999)
        print(n,len(fa[0]),len(fb[0]),len(g),int(inl.sum()) if inl is not None else 0, np.round(Hm,3).tolist() if Hm is not None else None,flush=True)
