import sys; sys.path.insert(0,'/home/claude/work')
from ortho import *; from gcp import blockmatch, feat
from ba1 import filt
def collect(O,res=0.5,step=120,T=120,Sr=50,minscore=0.3):
    ref=cv2.cvtColor(cv2.imread('/home/claude/work/ref_rgb.png'),cv2.COLOR_BGR2GRAY)
    gcps=[]; stats=[]
    for i,n in enumerate(O['names']):
        cam=O['cams'][i]; f=cam_footprint(cam); mn=np.floor(f.min(0)/10)*10-40; mx=np.ceil(f.max(0)/10)*10+40
        mn=np.maximum(mn,[R['x0'],R['y0']]); mx=np.minimum(mx,[R['x1'],R['y1']])
        bbox=(mn[0],mn[1],mx[0],mx[1])
        im=cv2.imread(f'/home/claude/work/small/{n}.png',0)
        im2=cv2.resize(im,None,fx=0.5,fy=0.5,interpolation=cv2.INTER_AREA)
        o,valid,nd=ortho(im2,0.125,cam,bbox,res)
        r0=int(round((R['y1']-mx[1])/R['res'])); c0=int(round((mn[0]-R['x0'])/R['res']))
        rc=ref[r0:r0+o.shape[0],c0:c0+o.shape[1]]
        m=blockmatch(o,rc,valid.astype(np.float32),step,T,Sr)
        if len(m)==0: stats.append((n,0)); continue
        g=m[(m[:,4]>minscore)&(m[:,4]>1.2*m[:,5])&(np.abs(m[:,2])<Sr-2)&(np.abs(m[:,3])<Sr-2)]
        for x,y,dx,dy,s,s2 in g:
            GX=mn[0]+(x+0.5)*res; GY=mx[1]-(y+0.5)*res
            px=project(cam[None],np.array([[GX-ORG[0],GY-ORG[1],float(demz(GX,GY)[0])]]))[0]
            TX=GX+dx*res; TY=GY-dy*res
            gcps.append((n,px,np.array([TX,TY,float(demz(TX,TY)[0])]),dx*res,-dy*res,s))
        stats.append((n,len(g)))
    return gcps,stats
if __name__=='__main__':
    O=pickle.load(open(sys.argv[1],'rb'))
    gcps,stats=collect(O,Sr=int(sys.argv[3]))
    print(stats)
    d=np.array([[g[3],g[4]] for g in gcps]); print('n',len(gcps),'shift median',np.median(d,0),'mad',np.median(np.abs(d-np.median(d,0)),0),'p90 |d|',np.percentile(np.linalg.norm(d,axis=1),90))
    pickle.dump(gcps,open(sys.argv[2],'wb'))
