import cv2,numpy as np,subprocess,os,time
X0,Y1,RR=367600.0,6634700.0,0.34; N=16384; ref=np.load('ref99.npy'); np.save('ref99_seul.npy',ref)
ts=1024*RR
for i in range(16):
    for j in range(16):
        blk=ref[j*1024:(j+1)*1024,i*1024:(i+1)*1024]
        if (blk>0).mean()>0.98: continue
        fn='o2k/%d_%d.jpg'%(i,j); bb=(X0+i*ts,Y1-(j+1)*ts,X0+(i+1)*ts,Y1-j*ts)
        if not os.path.exists(fn) or os.path.getsize(fn)<2000:
            u="https://data.geopf.fr/wms-r/wms?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&LAYERS=ORTHOIMAGERY.ORTHOPHOTOS2000-2005&STYLES=&CRS=EPSG:2154&BBOX=%f,%f,%f,%f&WIDTH=1024&HEIGHT=1024&FORMAT=image/jpeg"%bb
            subprocess.run(['curl','-s','-m','120','--retry','3','-o',fn,u]); time.sleep(0.3)
        im=cv2.imread(fn,0)
        if im is None: print('echec',fn); continue
        blk[:]=np.where(blk>0,blk,np.maximum(im,1))
np.save('ref99.npy',ref); cv2.imwrite('ref_prev.jpg',cv2.resize(ref,None,fx=1/16,fy=1/16,interpolation=cv2.INTER_AREA)); print((ref>0).mean())
