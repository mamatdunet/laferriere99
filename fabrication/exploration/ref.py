import json, numpy as np, pyproj, subprocess, os, cv2, rasterio
from rasterio.transform import from_origin
T=pyproj.Transformer.from_crs(4326,2154,always_xy=True)
d=json.load(open('/home/claude/dl/meta/images.json'))
fp={}
for f in d['features']:
    n=f['properties']['numero_image']
    if 8470<=n<=8509:
        c=np.array(f['geometry']['coordinates'][0]); x,y=T.transform(c[:,0],c[:,1]); fp[n]=np.c_[x,y].tolist()
json.dump(fp,open('fp.json','w'))
a=np.array([p for v in fp.values() for p in v])
x0,y0=np.floor(a.min(0)/500)*500-500; x1,y1=np.ceil(a.max(0)/500)*500+500
print(x0,y0,x1,y1)
os.makedirs('/home/claude/dl/ref',exist_ok=True)
res=0.5; W=int((x1-x0)/res); H=int((y1-y0)/res)
ref=np.zeros((H,W,3),np.uint8); ts=1000
for X in np.arange(x0,x1,ts):
    for Y in np.arange(y0,y1,ts):
        xe=min(X+ts,x1); ye=min(Y+ts,y1); w=int((xe-X)/res); h=int((ye-Y)/res)
        fn=f'/home/claude/dl/ref/o_{int(X)}_{int(Y)}.jpg'
        if not os.path.exists(fn):
            url=f"https://data.geopf.fr/wms-r/wms?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&LAYERS=ORTHOIMAGERY.ORTHOPHOTOS2000-2005&STYLES=&CRS=EPSG:2154&BBOX={X},{Y},{xe},{ye}&WIDTH={w}&HEIGHT={h}&FORMAT=image/jpeg"
            subprocess.run(['curl','-s','-m','120','--retry','3','-o',fn,url],check=True)
        im=cv2.imread(fn)
        c=int((X-x0)/res); r=int((y1-ye)/res); ref[r:r+h,c:c+w]=im
cv2.imwrite('ref_rgb.png',ref)
json.dump(dict(x0=x0,y1=y1,res=res,W=W,H=H,x1=x1,y0=y0),open('ref.json','w'))
# DEM 5 m
dr=5.0; w=int((x1-x0)/dr); h=int((y1-y0)/dr)
fn='/home/claude/dl/ref/dem.tif'
url=f"https://data.geopf.fr/wms-r/wms?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&LAYERS=ELEVATION.ELEVATIONGRIDCOVERAGE.HIGHRES&STYLES=&CRS=EPSG:2154&BBOX={x0},{y0},{x1},{y1}&WIDTH={w}&HEIGHT={h}&FORMAT=image/geotiff"
subprocess.run(['curl','-s','-m','120','-o',fn,url],check=True)
with rasterio.open(fn) as s:
    z=s.read(1); print(s.profile); print(z.min(),z.max(),z.mean())
np.save('dem.npy',z.astype(np.float32))
cv2.imwrite('ref_prev.jpg',cv2.resize(ref,None,fx=0.1,fy=0.1,interpolation=cv2.INTER_AREA))
