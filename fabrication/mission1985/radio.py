# vignettage par sens de vol + gain par cliche
import blk; from blk import *
B=pickle.load(open(W+'/ba2.pkl','rb')); cams=B['cams']
def heading(c):
    Rm=cv2.Rodrigues(c[:3])[0]; return np.degrees(np.arctan2(Rm[0,1],Rm[0,0]))
hd=np.array([heading(c) for c in cams]); grp=(np.abs(hd-hd[0])%360>90)&(np.abs(hd-hd[0])%360<270); grp=grp.astype(int)
print('groupes',grp.tolist())
Q=40; SZ=272
def tiny(n):
    im=cv2.imread(W+'/src/%d.tif'%n,0); c=CEN[n]; x0=int(c[0]-SZ*Q/2); y0=int(c[1]-SZ*Q/2)
    return cv2.resize(im[y0:y0+SZ*Q,x0:x0+SZ*Q],(SZ,SZ),interpolation=cv2.INTER_AREA).astype(np.float32)
TI={n:tiny(n) for n in NAMES}
yy,xx=np.mgrid[0:SZ,0:SZ]; fx=(xx-SZ/2+0.5)/(SZ/2); fy=(yy-SZ/2+0.5)/(SZ/2); r2=fx*fx+fy*fy
BAS=np.stack([np.ones_like(fx),fx,fy,fx*fx,fx*fy,fy*fy,r2*r2],-1)
m=(np.abs(fx)<0.93)&(np.abs(fy)<0.93); ff=[]
for g in (0,1):
    ims=[TI[n]/np.median(TI[n][m]) for i,n in enumerate(NAMES) if grp[i]==g]
    if not ims: ff.append([1,0,0,0,0,0,0]); continue
    med=np.median(np.stack(ims),0); co=np.linalg.lstsq(BAS[m],med[m],rcond=None)[0]; co/=co[0]; ff.append(co.tolist())
    print('groupe',g,len(ims),'coins/centre',round(float((BAS@co)[m].min()),2),round(float((BAS@co)[m].max()),2))
def flat(n,u,v):
    co=np.array(ff[grp[IDX[n]]]); a=u/(SZ*Q/2); b=v/(SZ*Q/2); r=a*a+b*b
    return co[0]+co[1]*a+co[2]*b+co[3]*a*a+co[4]*a*b+co[5]*b*b+co[6]*r*r
def val(n,uv):
    t=cv2.blur(TI[n],(3,3)); x=np.clip((uv[:,0]+SZ*Q/2)/Q,0,SZ-1).astype(int); y=np.clip((uv[:,1]+SZ*Q/2)/Q,0,SZ-1).astype(int)
    return t[y,x]/flat(n,uv[:,0],uv[:,1])
rows=[];rhs=[];wt=[]
for (a,b),(ia,ib) in T['pairs'].items():
    va=val(a,PTS[a][ia]); vb=val(b,PTS[b][ib]); ok=(va>15)&(vb>15)&(va<240)&(vb<240)
    if ok.sum()<30: continue
    r=np.zeros(NC); r[IDX[a]]=1; r[IDX[b]]=-1; rows.append(r); rhs.append(-np.median(np.log(va[ok]/vb[ok]))); wt.append(1)
A=np.array(rows+[np.ones(NC)*0.1]); bb=np.array(rhs+[0]); g=np.exp(np.linalg.lstsq(A,bb,rcond=None)[0])
print('gains',np.round(g,2).tolist())
pickle.dump(dict(ff=ff,grp=grp.tolist(),gain=g.tolist(),Q=Q,SZ=SZ),open(W+'/radio.pkl','wb'))
