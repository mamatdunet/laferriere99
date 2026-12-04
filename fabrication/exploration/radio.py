import sys; sys.path.insert(0,'/home/claude/work')
from ortho import *
O=pickle.load(open('ba3.pkl','rb')); names=O['names']
# flat field at 1/40 of orig (small/10)
grp={n:(0 if (8470<=n<=8476 or 8488<=n<=8498) else 1) for n in names}
yy,xx=np.mgrid[0:305,0:283]; cx,cy=CX/40,CY/40; x=(xx-cx)/140.0; y=(yy-cy)/140.0; r2=x*x+y*y
m=photo_mask(305,283)>0; ffg={}
for g in (0,1):
    ims=[cv2.resize(cv2.imread(f'small/{n}.png',0),(283,305),interpolation=cv2.INTER_AREA).astype(np.float32) for n in names if grp[n]==g]
    ffm=np.median(np.array(ims),0)
    B=np.stack([np.ones_like(x),x,y,x*x,x*y,y*y,r2*r2],-1)
    co=np.linalg.lstsq(B[m],ffm[m],rcond=None)[0]; ff=B@co
    ffg[g]=np.clip(co[0]/ff,0.6,2.0).astype(np.float32); print(g,'coeffs',np.round(co,1),'gain range',ffg[g][m].min(),ffg[g][m].max())
# per-image gains from overlaps at 4 m
res=4.0; bbox=(R['x0'],R['y0'],R['x1'],R['y1']); st=[];vs=[]
for i,n in enumerate(names):
    im=cv2.imread(f'small/{n}.png',0); im8=cv2.resize(im,None,fx=0.125,fy=0.125,interpolation=cv2.INTER_AREA)
    g8=cv2.resize(ffg[grp[n]],(im8.shape[1],im8.shape[0]))
    o,valid,nd=ortho(np.clip(im8*g8,0,255).astype(np.float32),1/32,O['cams'][i],bbox,res)
    st.append(o.astype(np.float16)); vs.append(valid)
rows=[];rhs=[]
for i in range(len(names)):
    for j in range(i+1,len(names)):
        ov=vs[i]&vs[j]
        if ov.sum()<2000: continue
        a=np.log(st[i][ov].astype(np.float32).mean()); b=np.log(st[j][ov].astype(np.float32).mean())
        r=np.zeros(len(names)); r[i]=1; r[j]=-1; rows.append(r); rhs.append(b-a)
rows.append(np.ones(len(names))*0.1); rhs.append(0)
lg=np.linalg.lstsq(np.array(rows),np.array(rhs),rcond=None)[0]; gains=np.exp(lg); print('gains',np.round(gains,3))
pickle.dump(dict(ffg=ffg,grp=grp,gains=gains),open('radio.pkl','wb'))
