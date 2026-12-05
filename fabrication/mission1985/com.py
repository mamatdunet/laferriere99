import cv2,numpy as np,json,os
cv2.setNumThreads(1)
W=os.path.dirname(os.path.abspath(__file__))
FP={int(k):v for k,v in json.load(open(W+'/all.json')).items()}
X0,Y1=367600.0,6634700.0; RR=0.34   # ref99 : niveau 4
DX0,DY0,DX1,DY1=367000.0,6629000.0,373500.0,6635500.0
DEM=np.load(W+'/dem.npy')
def demz(X,Y):
    X=np.asarray(X,float);Y=np.asarray(Y,float)
    r=np.clip((DY1-Y)/5.0-0.5,0,1298.999);c=np.clip((X-DX0)/5.0-0.5,0,1298.999)
    r0=r.astype(int);c0=c.astype(int);fr=r-r0;fc=c-c0
    return DEM[r0,c0]*(1-fr)*(1-fc)+DEM[r0,c0+1]*(1-fr)*fc+DEM[r0+1,c0]*fr*(1-fc)+DEM[r0+1,c0+1]*fr*fc
S=3.2
def small(n):
    f=W+'/small/%d.png'%n
    if not os.path.exists(f):
        os.makedirs(W+'/small',exist_ok=True)
        im=cv2.imread(W+'/src/%d.tif'%n,0); cv2.imwrite(f,cv2.resize(im,None,fx=1/S,fy=1/S,interpolation=cv2.INTER_AREA))
    return cv2.imread(f,0)
def frame(im):
    """cadre photo dans l'image reduite: (x0,x1,y0,y1)"""
    h,w=im.shape; b=cv2.blur(im,(9,9))
    col=np.median(b[h//4:3*h//4],0); row=np.median(b[:,w//4:3*w//4],1)
    def edges(v):
        ok=np.where(v>35)[0]; return ok[0],ok[-1]
    return (*edges(col),*edges(row))
