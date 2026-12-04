import sys; sys.path.insert(0,'/home/claude/work')
from ortho import *
O=pickle.load(open('/home/claude/work/ba3.pkl','rb')); names=O['names']; RD=pickle.load(open('/home/claude/work/radio.pkl','rb'))
FOOT=[cam_footprint(c) for c in O['cams']]
def render_block(bbox,res,loader,scale,band=24.0):
    """returns uint8 mosaic block and coverage mask"""
    x0,y0,x1,y1=bbox; W=int(round((x1-x0)/res)); H=int(round((y1-y0)/res))
    cand=[i for i,f in enumerate(FOOT) if f[:,0].max()>x0 and f[:,0].min()<x1 and f[:,1].max()>y0 and f[:,1].min()<y1]
    layers=[]
    for i in cand:
        cam=O['cams'][i]
        # quick validity test on coarse grid before loading image
        o,valid,nd=ortho(np.zeros((2,2),np.uint8),1e-9,cam,bbox,res)
        if not valid.any(): continue
        layers.append((i,valid,nd))
    if not layers: return None,None
    ndmin=np.full((H,W),1e9,np.float32)
    for i,valid,nd in layers: ndmin=np.where(valid,np.minimum(ndmin,nd),ndmin)
    acc=np.zeros((H,W),np.float32); ws=np.zeros((H,W),np.float32)
    for i,valid,nd in layers:
        w=np.clip(1-(nd-ndmin)/band,0,1)*valid
        if w.max()<=0: continue
        img=loader(names[i]); cam=O['cams'][i]
        o,_,_=ortho(img,scale,cam,bbox,res,interp=cv2.INTER_CUBIC)
        g,_,_=ortho(RD['ffg'][RD['grp'][names[i]]],1/40,cam,bbox,res)
        acc+=w*o.astype(np.float32)*g*RD['gains'][i]; ws+=w
    cov=ws>0
    out=np.zeros((H,W),np.uint8); out[cov]=np.clip(acc[cov]/ws[cov]+0.5,0,255).astype(np.uint8)
    return out,cov
if __name__=='__main__':
    def loader(n): return cv2.imread(f'/home/claude/work/small/{n}.png',0)
    a=np.concatenate(FOOT); mn=np.floor(a.min(0)/100)*100; mx=np.ceil(a.max(0)/100)*100; print(mn,mx)
    import functools
    loader=functools.lru_cache(maxsize=16)(loader)
    res=0.5; B=1000.0; W=int((mx[0]-mn[0])/res); H=int((mx[1]-mn[1])/res)
    out=np.zeros((H,W),np.uint8); cov=np.zeros((H,W),bool)
    for X in np.arange(mn[0],mx[0],B):
        for Y in np.arange(mn[1],mx[1],B):
            o,c=render_block((X,Y,min(X+B,mx[0]),min(Y+B,mx[1])),res,loader,0.25)
            if o is None: continue
            r=int((mx[1]-min(Y+B,mx[1]))/res); cc=int((X-mn[0])/res)
            out[r:r+o.shape[0],cc:cc+o.shape[1]]=o; cov[r:r+o.shape[0],cc:cc+o.shape[1]]=c
    json.dump(dict(x0=float(mn[0]),y1=float(mx[1]),res=res),open('mos05.json','w'))
    cv2.imwrite('mos05.png',out); np.save('cov05.npy',cov); print(out.shape,cov.mean())
    cv2.imwrite('mos_prev.jpg',cv2.resize(out,None,fx=0.125,fy=0.125,interpolation=cv2.INTER_AREA))
