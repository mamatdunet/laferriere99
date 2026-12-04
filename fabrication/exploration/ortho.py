import sys; sys.path.insert(0,'/home/claude/work')
import ba; from ba import *
def cam_footprint(cam):
    Rm=cv2.Rodrigues(cam[:3])[0]; out=[]
    for u,v in ((FX0,FY0),(FX1,FY0),(FX1,FY1),(FX0,FY1)):
        ray=Rm.T@np.linalg.inv(K)@np.array([u,v,1.]); s=(90-cam[5])/ray[2]; out.append(cam[3:5]+s*ray[:2]+ORG[:2])
    return np.array(out)
def ortho(img,scale,cam,bbox,res,margin=(0.045,0.94,0.11,0.945),interp=cv2.INTER_LINEAR):
    """img at 'scale' (px per orig px). bbox=(x0,y0,x1,y1) L93. returns ortho, valid mask, nadir-distance(px orig)"""
    x0,y0,x1,y1=bbox; W=int(round((x1-x0)/res)); H=int(round((y1-y0)/res))
    step=8; gw=W//step+2; gh=H//step+2
    gx=x0+(np.arange(gw)*step+0.5)*res; gy=y1-(np.arange(gh)*step+0.5)*res
    GX,GY=np.meshgrid(gx,gy); Z=demz(GX.ravel(),GY.ravel())
    P=np.c_[GX.ravel()-ORG[0],GY.ravel()-ORG[1],Z]
    uv=project(np.tile(cam,(len(P),1)),P).reshape(gh,gw,2).astype(np.float32)
    # upsample projection grid (smooth) to full res
    M=np.float32([[step,0,0],[0,step,0]])
    mapx=cv2.warpAffine(uv[:,:,0],M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    mapy=cv2.warpAffine(uv[:,:,1],M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    valid=(mapx>margin[0]*W0)&(mapx<margin[1]*W0)&(mapy>margin[2]*H0)&(mapy<margin[3]*H0)
    nd=np.hypot(mapx-CX,mapy-CY)
    o=cv2.remap(img,mapx*scale+(scale-1)*0.5,mapy*scale+(scale-1)*0.5,interp,borderMode=cv2.BORDER_CONSTANT)
    return o,valid,nd
