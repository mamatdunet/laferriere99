# rendu de la mosaique 1985 sur la grille de tuiles de 1999
import sys,functools,blk; from blk import *
B=pickle.load(open(W+'/ba2.pkl','rb')); CAMS=B['cams']; RD=pickle.load(open(W+'/radio.pkl','rb'))
OUT=os.environ.get('OUT',W+'/tiles85'); QJ=int(os.environ.get('QJ','88'))
RES=0.085; TS=2048; NT=30; NZ=6
EX0,EY0,EX1,EY1=367700.0,6629700.0,372700.0,6634650.0
USE=[i for i in range(NC) if B['cnt'][i]>=int(os.environ.get('MINGCP','8'))]
ROT=[cv2.Rodrigues(c[:3])[0] for c in CAMS]; FOOT=[footprint(c) for c in CAMS]
def proj(i,Pw):
    d=(Pw-CAMS[i,3:6])@ROT[i].T; return FPX*d[:,0]/d[:,2],FPX*d[:,1]/d[:,2]
def maps(i,bx,by):
    step=8; g=TS//step+2
    GX,GY=np.meshgrid(X0+(bx+np.arange(g)*step+0.5)*RES,Y1-(by+np.arange(g)*step+0.5)*RES); Z=demz(GX.ravel(),GY.ravel())
    u,v=proj(i,np.c_[GX.ravel()-ORG[0],GY.ravel()-ORG[1],Z]); M=np.float32([[step,0,0],[0,step,0]])
    return (cv2.warpAffine(u.reshape(g,g).astype(np.float32),M,(TS,TS),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE),
            cv2.warpAffine(v.reshape(g,g).astype(np.float32),M,(TS,TS),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE))
@functools.lru_cache(maxsize=10)
def load(i): return cv2.imread(W+'/src/%d.tif'%NAMES[i],0)
def flat(i,u,v):
    co=RD['ff'][RD['grp'][i]]; h=RD['SZ']*RD['Q']/2; a=u/h; b=v/h; r=a*a+b*b
    return co[0]+co[1]*a+co[2]*b+co[3]*a*a+co[4]*a*b+co[5]*b*b+co[6]*r*r
def render(bx,by,band=24.0,margin=260):
    bb=(X0+bx*RES,Y1-(by+TS)*RES,X0+(bx+TS)*RES,Y1-by*RES); L=[]
    if bb[2]<EX0 or bb[0]>EX1 or bb[3]<EY0 or bb[1]>EY1: return None,None
    for i in USE:
        f=FOOT[i]
        if not (f[:,0].max()>bb[0] and f[:,0].min()<bb[2] and f[:,1].max()>bb[1] and f[:,1].min()<bb[3]): continue
        mx,my=maps(i,bx,by); fr=T['fr'][NAMES[i]]; hw=(fr[1]-fr[0])/2-margin; hh=(fr[3]-fr[2])/2-margin
        valid=(np.abs(mx)<hw)&(np.abs(my)<hh)
        if not valid.any(): continue
        L.append((i,mx,my,valid,np.hypot(mx,my)))
    if not L: return None,None
    ndmin=np.full((TS,TS),1e9,np.float32)
    for i,mx,my,valid,nd in L: ndmin=np.where(valid,np.minimum(ndmin,nd),ndmin)
    acc=np.zeros((TS,TS),np.float32); ws=np.zeros((TS,TS),np.float32)
    for i,mx,my,valid,nd in L:
        wt=np.clip(1-(nd-ndmin)/band,0,1)*valid
        if wt.max()<=0: continue
        c=CEN[NAMES[i]]; o=cv2.remap(load(i),mx+np.float32(c[0]),my+np.float32(c[1]),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
        acc+=wt*o.astype(np.float32)*(RD['gain'][i]/np.clip(flat(i,mx,my),0.5,2.0)); ws+=wt
    gx=X0+(bx+np.arange(TS)+0.5)*RES; gy=Y1-(by+np.arange(TS)+0.5)*RES
    cov=(ws>0)&((gx>=EX0)&(gx<=EX1))[None,:]&((gy>=EY0)&(gy<=EY1))[:,None]
    if not cov.any(): return None,None
    out=np.zeros((TS,TS),np.uint8); out[cov]=np.clip(acc[cov]/ws[cov]+0.5,1,255).astype(np.uint8)
    return out,cov
def path(z,x,y): return '%s/%d/%d/%d'%(OUT,z,x,y)
def save(z,x,y,img,cov):
    os.makedirs('%s/%d/%d'%(OUT,z,x),exist_ok=True)
    if cov.all(): cv2.imwrite(path(z,x,y)+'.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,QJ]); return 0
    cv2.imwrite(path(z,x,y)+'.webp',cv2.merge([img,img,img,(cov*255).astype(np.uint8)]),[cv2.IMWRITE_WEBP_QUALITY,QJ]); return 1
def job(b):
    o,c=render(b[0]*TS,b[1]*TS)
    if o is None: return b,None
    return b,save(NZ,b[0],b[1],o,c)
if __name__=='__main__':
    from multiprocessing import Pool
    if len(sys.argv)>1:
        bl=[tuple(map(int,a.split(','))) for a in sys.argv[1:]]
    else: bl=[(x,y) for x in range(NT) for y in range(NT)]
    bl.sort(key=lambda b:((b[0]*0.6+b[1]*0.8)//5,b[0]))   # le long des bandes, pour le cache
    IDXT={}
    with Pool(4) as p:
        for k,(b,r) in enumerate(p.imap(job,bl,chunksize=6)):
            if r is not None: IDXT['%d/%d/%d'%(NZ,b[0],b[1])]=r
            if k%60==0: print(k,len(IDXT),flush=True)
    if len(sys.argv)>1: sys.exit()
    def read(z,x,y):
        k='%d/%d/%d'%(z,x,y)
        if IDXT[k]==0: return cv2.imread(path(z,x,y)+'.jpg',0),np.full((TS,TS),255,np.uint8)
        im=cv2.imread(path(z,x,y)+'.webp',cv2.IMREAD_UNCHANGED); return im[:,:,0],im[:,:,3]
    for z in range(NZ-1,-1,-1):
        kids=[tuple(map(int,k.split('/')[1:])) for k in list(IDXT) if k.startswith('%d/'%(z+1))]
        for px,py in sorted({(x//2,y//2) for x,y in kids}):
            g=np.zeros((2*TS,2*TS),np.uint8); a=np.zeros((2*TS,2*TS),np.uint8)
            for dx in (0,1):
                for dy in (0,1):
                    if '%d/%d/%d'%(z+1,2*px+dx,2*py+dy) in IDXT:
                        im,al=read(z+1,2*px+dx,2*py+dy); g[dy*TS:(dy+1)*TS,dx*TS:(dx+1)*TS]=im; a[dy*TS:(dy+1)*TS,dx*TS:(dx+1)*TS]=al
            gf=cv2.resize(g.astype(np.float32)*(a>0),(TS,TS),interpolation=cv2.INTER_AREA); af=cv2.resize((a>0).astype(np.float32),(TS,TS),interpolation=cv2.INTER_AREA)
            cov=af>0.5
            if not cov.any(): continue
            img=np.zeros((TS,TS),np.uint8); img[cov]=np.clip(gf[cov]/af[cov]+0.5,1,255); IDXT['%d/%d/%d'%(z,px,py)]=save(z,px,py,img,cov)
    json.dump(IDXT,open(OUT+'/index.json','w'),separators=(',',':')); print('tuiles',len(IDXT))
