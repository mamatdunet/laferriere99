import sys; sys.path.insert(0,'/home/claude/work')
from common import *
import pickle, itertools
cv2.setNumThreads(2)
sift=cv2.SIFT_create(nfeatures=12000,contrastThreshold=0.03)
F={}
for n in sorted(fp):
    im=cv2.imread(f'small/{n}.png',0); h,w=im.shape
    k,d=sift.detectAndCompute(im,photo_mask(h,w))
    d=d/(d.sum(1,keepdims=True)+1e-7); d=np.sqrt(d).astype(np.float32)
    F[n]=(np.float32([q.pt for q in k])*4,d)   # original px coords
    print(n,len(k),flush=True)
cen={n:fp[n][:-1].mean(0) for n in fp}
fl=cv2.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=64))
pairs={}
for a,b in itertools.combinations(sorted(fp),2):
    if np.linalg.norm(cen[a]-cen[b])>950: continue
    m=fl.knnMatch(F[a][1],F[b][1],k=2)
    g=[x for x,y in m if x.distance<0.75*y.distance]
    if len(g)<30: print(a,b,len(g),'few'); continue
    pa=np.float32([F[a][0][x.queryIdx] for x in g]); pb=np.float32([F[b][0][x.trainIdx] for x in g])
    Fm,inl=cv2.findFundamentalMat(pa,pb,cv2.FM_RANSAC,6.0,0.999)
    if Fm is None: continue
    inl=inl.ravel().astype(bool)
    ia=np.array([x.queryIdx for x in g])[inl]; ib=np.array([x.trainIdx for x in g])[inl]
    print(a,b,len(g),int(inl.sum()),flush=True)
    if inl.sum()>=25: pairs[(a,b)]=(ia,ib)
pickle.dump(dict(pts={n:F[n][0] for n in F},pairs=pairs),open('ties.pkl','wb'))
