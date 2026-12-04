import sys; sys.path.insert(0,'/home/claude/work')
import ba; from ba import *
O=pickle.load(open(sys.argv[1],'rb')); G=pickle.load(open(sys.argv[2],'rb'))
gcps=[(g[0],g[1],g[2]) for g in G]
out=ba.run(gcps=gcps,cam0=O['cams'],verbose=1,stages=((10.,30),(3.,60)),prior_w=0.0,zprior_w=0.0,gcp_w=float(sys.argv[4]),zw=0.3)
out['gcps']=gcps; pickle.dump(out,open(sys.argv[3],'wb'))
c=out['cams']; print('H above 85:',np.round(c[:,5]-85).astype(int).tolist())
z=out['X'][:,2]; zd=demz(out['X'][:,0],out['X'][:,1]); print('tie Z - DEM: median',np.median(z-zd),'mad',np.median(np.abs(z-zd-np.median(z-zd))))
e=out['gcp_err']*0.088; print('gcp err m: median',np.median(e),'p75',np.percentile(e,75),'p90',np.percentile(e,90))
