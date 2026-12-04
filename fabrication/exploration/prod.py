import sys, os, time, functools
sys.path.insert(0,'/home/claude/work')
from ortho import *
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window
cv2.setNumThreads(2)
O=pickle.load(open('/home/claude/work/ba3.pkl','rb')); names=O['names']; RD=pickle.load(open('/home/claude/work/radio.pkl','rb'))
MK=json.load(open('/home/claude/work/marks.json')); MK={int(k):v for k,v in MK.items() if v[3]>0.3}
good=np.array([v[:2] for v in MK.values()]); MKM=good.mean(0)
FOOT=[cam_footprint(c) for c in O['cams']]
FR={int(k):v for k,v in json.load(open('/home/claude/work/frames.json')).items()}
RES=0.085; X0,Y1=367600.0,6634700.0; X1,Y0=372800.0,6629600.0
TS=1024; BL=2048
W=int(np.ceil((X1-X0)/RES/BL))*BL; H=int(np.ceil((Y1-Y0)/RES/BL))*BL
OUT='/home/claude/out'; NZ=7   # native zoom index
MARG=(0.045,0.94,0.11,0.945)
def maps(cam,bx,by,w,h):
    step=8; gw=w//step+2; gh=h//step+2
    gx=X0+(bx+np.arange(gw)*step+0.5)*RES; gy=Y1-(by+np.arange(gh)*step+0.5)*RES
    GX,GY=np.meshgrid(gx,gy); Z=demz(GX.ravel(),GY.ravel())
    P=np.c_[GX.ravel()-ORG[0],GY.ravel()-ORG[1],Z]
    uv=project(np.tile(cam,(len(P),1)),P).reshape(gh,gw,2).astype(np.float32)
    M=np.float32([[step,0,0],[0,step,0]])
    return (cv2.warpAffine(uv[:,:,0],M,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE),
            cv2.warpAffine(uv[:,:,1],M,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE))
@functools.lru_cache(maxsize=12)
def load(n): return cv2.imread(f'/home/claude/dl/img/{n}.tif',cv2.IMREAD_GRAYSCALE)
def render(bx,by,band=24.0):
    w=h=BL; bb=(X0+bx*RES,Y1-(by+h)*RES,X0+(bx+w)*RES,Y1-by*RES)
    L=[]
    for i,f in enumerate(FOOT):
        if not(f[:,0].max()>bb[0] and f[:,0].min()<bb[2] and f[:,1].max()>bb[1] and f[:,1].min()<bb[3]): continue
        n=names[i]; mx,my=maps(O['cams'][i],bx,by,w,h)
        fx0,fx1,fy0,fy1=FR[n]; I=200
        valid=(mx>fx0+I)&(mx<fx1-I)&(my>fy0+I)&(my<fy1-I)
        if not valid.any(): continue
        nd=np.hypot(mx-(fx0+fx1)/2,my-(fy0+fy1)/2)
        if n in MK:
            d=np.hypot(mx-MK[n][0],my-MK[n][1]); nd=nd+np.clip((MK[n][2]+60-d)/20,0,1)*4000
        L.append((i,mx,my,valid,nd))
    if not L: return None,None
    ndmin=np.full((h,w),1e9,np.float32)
    for i,mx,my,valid,nd in L: ndmin=np.where(valid,np.minimum(ndmin,nd),ndmin)
    acc=np.zeros((h,w),np.float32); ws=np.zeros((h,w),np.float32)
    for i,mx,my,valid,nd in L:
        wt=np.clip(1-(nd-ndmin)/band,0,1)*valid
        if wt.max()<=0: continue
        o=cv2.remap(load(names[i]),mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
        g=cv2.remap(RD['ffg'][RD['grp'][names[i]]],mx/40,my/40,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        acc+=wt*o.astype(np.float32)*(g*RD['gains'][i]); ws+=wt
    cov=ws>0
    if not cov.any(): return None,None
    out=np.zeros((h,w),np.uint8); out[cov]=np.clip(acc[cov]/ws[cov]+0.5,1,255).astype(np.uint8)
    return out,cov
def save_tile(z,tx,ty,img,cov,edges):
    if not cov.any(): return
    d=f'{OUT}/tiles/{z}/{tx}'; os.makedirs(d,exist_ok=True)
    if cov.all(): cv2.imwrite(f'{d}/{ty}.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,92])
    else:
        a=(cov*255).astype(np.uint8); cv2.imwrite(f'{d}/{ty}.webp',cv2.merge([img,img,img,a]),[cv2.IMWRITE_WEBP_QUALITY,92]); edges.append(f'{z}/{tx}/{ty}')
if __name__=='__main__':
    test=len(sys.argv)>1 and sys.argv[1]=='test'
    if test:
        for k,(X,Y) in enumerate(((370300,6632600),(369200,6631500),(371500,6633300))):
            bx=int((X-X0)/RES)//BL*BL; by=int((Y1-Y)/RES)//BL*BL; t=time.time()
            o,c=render(bx,by); print(bx,by,None if o is None else c.mean(),round(time.time()-t,1),'s')
            cv2.imwrite(f'/home/claude/work/test{k}.png',o); cv2.imwrite(f'/home/claude/work/test{k}_crop.jpg',o[500:1400,500:1700],[cv2.IMWRITE_JPEG_QUALITY,92])
        sys.exit()
    os.makedirs(OUT,exist_ok=True); edges=[]
    prof=dict(driver='GTiff',width=W,height=H,count=1,dtype='uint8',crs='EPSG:2154',transform=from_origin(X0,Y1,RES,RES),tiled=True,blockxsize=512,blockysize=512,compress='JPEG',jpeg_quality=92,photometric='MINISBLACK',nodata=0,BIGTIFF='YES')
    # block order along strips direction to keep image cache warm
    blocks=[(bx,by) for by in range(0,H,BL) for bx in range(0,W,BL)]
    blocks.sort(key=lambda b:((b[0]*0.42+b[1]*0.9)//(6*BL), b[0]))
    t0=time.time(); nb=0
    with rasterio.open(f'{OUT}/La_Ferriere_1999_ortho_L93.tif','w',**prof) as dst:
        for k,(bx,by) in enumerate(blocks):
            o,c=render(bx,by)
            if o is None: continue
            nb+=1; dst.write(o,1,window=Window(bx,by,BL,BL))
            for j in range(0,BL,TS):
                for i in range(0,BL,TS): save_tile(NZ,(bx+i)//TS,(by+j)//TS,o[j:j+TS,i:i+TS],c[j:j+TS,i:i+TS],edges)
            if nb%20==0: print('blocks',nb,k,len(blocks),round(time.time()-t0),'s',flush=True)
    json.dump(edges,open(f'{OUT}/edges_native.json','w')); print('render done',nb,round(time.time()-t0),flush=True)
