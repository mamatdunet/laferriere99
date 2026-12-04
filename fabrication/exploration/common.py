import cv2, numpy as np, json
fp={int(k):np.array(v) for k,v in json.load(open('/home/claude/work/fp.json')).items()}
R=json.load(open('/home/claude/work/ref.json'))
W0,H0=11322,12185
# photo area corners in original pixels (TL,TR,BR,BL), approximate
FX0,FX1,FY0,FY1=0.022*W0,0.962*W0,0.088*H0,0.967*H0
CORN=np.float32([[FX0,FY0],[FX1,FY0],[FX1,FY1],[FX0,FY1]])
def init_H(n,order=(2,4,6,0)):
    a=fp[n]; dst=np.float32([a[i] for i in order])
    return cv2.getPerspectiveTransform(CORN,(dst-a.mean(0)).astype(np.float32)), a.mean(0)
def photo_mask(h,w):
    m=np.zeros((h,w),np.uint8); m[int(.11*h):int(.945*h), int(.045*w):int(.94*w)]=255; return m
def warp_small(n,H,c,bbox,res):
    """H maps original px -> (X-c). returns north-up image over bbox=(x0,y0,x1,y1)"""
    im=cv2.imread(f'/home/claude/work/small/{n}.png',0); h,w=im.shape
    x0,y0,x1,y1=bbox; Wd=int((x1-x0)/res); Hd=int((y1-y0)/res)
    S4=np.diag([4.,4.,1.])            # small px -> orig px
    A=np.array([[1/res,0,(c[0]-x0)/res],[0,-1/res,(y1-c[1])/res],[0,0,1]])
    M=A@H@S4
    out=cv2.warpPerspective(im,M,(Wd,Hd),flags=cv2.INTER_AREA)
    msk=cv2.warpPerspective(photo_mask(h,w),M,(Wd,Hd),flags=cv2.INTER_NEAREST)
    return out,msk
def ref_crop(ref,bbox):
    x0,y0,x1,y1=bbox; r=R['res']
    return ref[int((R['y1']-y1)/r):int((R['y1']-y0)/r), int((x0-R['x0'])/r):int((x1-R['x0'])/r)]
