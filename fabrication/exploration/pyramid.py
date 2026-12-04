import cv2, numpy as np, os, json, glob
OUT='/home/claude/out'; NZ=7; TS=1024
def scan(z):
    d={}
    for p in glob.glob(f'{OUT}/tiles/{z}/*/*'):
        x=int(p.split('/')[-2]); y,ext=os.path.basename(p).split('.'); d[(x,int(y))]=ext
    return d
def read(z,x,y,ext):
    p=f'{OUT}/tiles/{z}/{x}/{y}.{ext}'
    if ext=='jpg': return cv2.imread(p,0),np.full((TS,TS),255,np.uint8)
    im=cv2.imread(p,cv2.IMREAD_UNCHANGED); return im[:,:,0],im[:,:,3]
idx={}
cur=scan(NZ)
for (x,y),e in cur.items(): idx[f'{NZ}/{x}/{y}']=0 if e=='jpg' else 1
for z in range(NZ-1,-1,-1):
    parents=sorted({(x//2,y//2) for x,y in cur})
    for px,py in parents:
        g=np.zeros((2*TS,2*TS),np.uint8); a=np.zeros((2*TS,2*TS),np.uint8)
        for dx in (0,1):
            for dy in (0,1):
                k=(2*px+dx,2*py+dy)
                if k in cur:
                    im,al=read(z+1,k[0],k[1],cur[k]); g[dy*TS:(dy+1)*TS,dx*TS:(dx+1)*TS]=im; a[dy*TS:(dy+1)*TS,dx*TS:(dx+1)*TS]=al
        # alpha-weighted downsample
        gf=cv2.resize(g.astype(np.float32)*(a>0),(TS,TS),interpolation=cv2.INTER_AREA); af=cv2.resize((a>0).astype(np.float32),(TS,TS),interpolation=cv2.INTER_AREA)
        cov=af>0.5; img=np.zeros((TS,TS),np.uint8); img[cov]=np.clip(gf[cov]/af[cov]+0.5,1,255)
        if not cov.any(): continue
        d=f'{OUT}/tiles/{z}/{px}'; os.makedirs(d,exist_ok=True)
        if cov.all(): cv2.imwrite(f'{d}/{py}.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,92]); idx[f'{z}/{px}/{py}']=0
        else: cv2.imwrite(f'{d}/{py}.webp',cv2.merge([img,img,img,(cov*255).astype(np.uint8)]),[cv2.IMWRITE_WEBP_QUALITY,92]); idx[f'{z}/{px}/{py}']=1
    cur=scan(z); print(z,len(cur),flush=True)
open(f'{OUT}/tiles.js','w').write('window.TILES='+json.dumps(idx,separators=(',',':'))+';')
print('total tiles',len(idx))
