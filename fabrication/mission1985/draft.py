import blk; from blk import *
B=pickle.load(open(W+'/ba0.pkl','rb')); sol=B['sol']; res=1.0; N=5600
ref=cv2.resize(np.load(W+'/ref99.npy'),None,fx=RR/res,fy=RR/res,interpolation=cv2.INTER_AREA)
ref=np.pad(ref,((0,N-ref.shape[0]),(0,N-ref.shape[1])))
acc=np.zeros((N,N),np.uint8); wsum=np.zeros((N,N),np.float32); best=np.full((N,N),-1,np.int16)
for i,n in enumerate(NAMES):
    A=sol[i]; im=small(n); h,w=im.shape
    # px reduit -> px centre -> sol -> raster
    M=np.array([[A[0,0]*S,A[0,1]*S,A[0,2]+ORG[0]-A[0,0]*CEN[n][0]-A[0,1]*CEN[n][1]],[A[1,0]*S,A[1,1]*S,A[1,2]+ORG[1]-A[1,0]*CEN[n][0]-A[1,1]*CEN[n][1]]])
    M2=np.array([[1/res,0],[0,-1/res]])@M; M2[:,2]+=[-X0/res,Y1/res]
    o=cv2.warpAffine(im,M2,(N,N),flags=cv2.INTER_AREA)
    fr=np.array(T['fr'][n])/S; m=np.zeros((h,w),np.uint8); m[int(fr[2])+40:int(fr[3])-40,int(fr[0])+40:int(fr[1])-40]=255
    wo=cv2.warpAffine(cv2.distanceTransform(m,cv2.DIST_L2,3),M2,(N,N),flags=cv2.INTER_LINEAR)
    upd=wo>wsum; acc[upd]=o[upd]; wsum[upd]=wo[upd]; best[upd]=i
cv2.imwrite('draft.png',acc); np.save('draft_idx.npy',best); cv2.imwrite('ref1m.png',ref)
cv2.imwrite('draft_prev.jpg',cv2.resize(acc,None,fx=0.2,fy=0.2,interpolation=cv2.INTER_AREA)); cv2.imwrite('ref_prev.jpg',cv2.resize(ref,None,fx=0.2,fy=0.2,interpolation=cv2.INTER_AREA))
def feat(im):
    im=cv2.GaussianBlur(im.astype(np.float32),(0,0),1.5); gx=cv2.Sobel(im,cv2.CV_32F,1,0); gy=cv2.Sobel(im,cv2.CV_32F,0,1)
    g=np.sqrt(gx*gx+gy*gy); return np.clip(g/(cv2.GaussianBlur(g,(0,0),40)+5.0),0,4)
def blockmatch(dr,rf,valid,step,Tt,Sr):
    fd=feat(dr); fr=feat(rf); H,Wd=dr.shape; out=[]
    for y in range(Tt+Sr,H-Tt-Sr,step):
        for x in range(Tt+Sr,Wd-Tt-Sr,step):
            if valid[y-Tt:y+Tt,x-Tt:x+Tt].mean()<0.98: continue
            t=fd[y-Tt:y+Tt,x-Tt:x+Tt]
            if t.std()<0.15: continue
            r=cv2.matchTemplate(fr[y-Tt-Sr:y+Tt+Sr,x-Tt-Sr:x+Tt+Sr],t,cv2.TM_CCOEFF_NORMED); _,mx,_,loc=cv2.minMaxLoc(r)
            r2=r.copy(); cv2.circle(r2,loc,12,-1,-1); lx,ly=loc; dx=dy=0.0
            if 0<lx<r.shape[1]-1 and 0<ly<r.shape[0]-1:
                a,b,c=r[ly,lx-1],r[ly,lx],r[ly,lx+1]; dx=0.5*(a-c)/(a-2*b+c+1e-9); a,b,c=r[ly-1,lx],r[ly,lx],r[ly+1,lx]; dy=0.5*(a-c)/(a-2*b+c+1e-9)
            out.append((x,y,lx+dx-Sr,ly+dy-Sr,mx,r2.max()))
    return np.array(out)
if __name__=='__main__':
    valid=((best>=0)&(cv2.erode((ref>0).astype(np.uint8),np.ones((5,5),np.uint8))>0)).astype(np.float32)
    m=blockmatch(acc,ref,valid,100,100,200); np.save('gcp_raw.npy',m)
    g=m[(m[:,4]>0.25)&(m[:,4]>1.25*m[:,5])]; print(len(m),len(g),'dx',np.median(g[:,2]),'dy',np.median(g[:,3]),'ecarts',g[:,2].std(),g[:,3].std())
    vis=cv2.cvtColor(acc,cv2.COLOR_GRAY2BGR)
    for x,y,dx,dy,s,s2 in g: cv2.arrowedLine(vis,(int(x),int(y)),(int(x+dx),int(y+dy)),(0,0,255),5,tipLength=0.3)
    cv2.imwrite('gcp_vis.jpg',cv2.resize(vis,None,fx=0.2,fy=0.2,interpolation=cv2.INTER_AREA))
