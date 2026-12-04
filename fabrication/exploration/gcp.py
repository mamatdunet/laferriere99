import sys; sys.path.insert(0,'/home/claude/work')
from common import *
def feat(im):
    im=cv2.GaussianBlur(im.astype(np.float32),(0,0),1.5)
    gx=cv2.Sobel(im,cv2.CV_32F,1,0); gy=cv2.Sobel(im,cv2.CV_32F,0,1)
    g=np.sqrt(gx*gx+gy*gy); g=g/(cv2.GaussianBlur(g,(0,0),40)+5.0)
    return np.clip(g,0,4)
def blockmatch(dr,rf,valid,step,T,Sr,minscore=0.25):
    fd=feat(dr); fr=feat(rf); H,W=dr.shape; out=[]
    for y in range(T+Sr,H-T-Sr,step):
        for x in range(T+Sr,W-T-Sr,step):
            if valid[y-T:y+T,x-T:x+T].mean()<0.98: continue
            t=fd[y-T:y+T,x-T:x+T]
            if t.std()<0.15: continue
            s=fr[y-T-Sr:y+T+Sr,x-T-Sr:x+T+Sr]
            r=cv2.matchTemplate(s,t,cv2.TM_CCOEFF_NORMED)
            _,mx,_,loc=cv2.minMaxLoc(r)
            r2=r.copy(); cv2.circle(r2,loc,12,-1,-1); m2=r2.max()
            # subpixel
            lx,ly=loc; dx=dy=0.0
            if 0<lx<r.shape[1]-1 and 0<ly<r.shape[0]-1:
                a,b,c=r[ly,lx-1],r[ly,lx],r[ly,lx+1]; dx=0.5*(a-c)/(a-2*b+c+1e-9)
                a,b,c=r[ly-1,lx],r[ly,lx],r[ly+1,lx]; dy=0.5*(a-c)/(a-2*b+c+1e-9)
            out.append((x,y,lx+dx-Sr,ly+dy-Sr,mx,m2))
    return np.array(out)
if __name__=='__main__':
    dr=cv2.imread('draft.png',0); rf=cv2.imread('ref1m.png',0); idx=np.load('draft_idx.npy')
    m=blockmatch(dr,rf,(idx>=0).astype(np.float32),100,100,180)
    np.save('gcp_raw.npy',m)
    good=(m[:,4]>0.25)&(m[:,4]>1.25*m[:,5])
    print(len(m),good.sum()); g=m[good]
    print('dx median',np.median(g[:,2]),'dy',np.median(g[:,3]),'std',g[:,2].std(),g[:,3].std())
    # plot vectors
    vis=cv2.cvtColor(dr,cv2.COLOR_GRAY2BGR)
    for x,y,dx,dy,s,s2 in g: cv2.arrowedLine(vis,(int(x),int(y)),(int(x+dx),int(y+dy)),(0,0,255),4,tipLength=0.3)
    cv2.imwrite('gcp_vis.jpg',cv2.resize(vis[973:5684,722:5695],None,fx=0.25,fy=0.25,interpolation=cv2.INTER_AREA))
