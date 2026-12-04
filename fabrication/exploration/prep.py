import cv2, sys, os, glob
cv2.setNumThreads(2)
src='/home/claude/dl/img'; out='/home/claude/work/small'; os.makedirs(out,exist_ok=True)
for p in sorted(glob.glob(src+'/*.tif')):
    im=cv2.imread(p,cv2.IMREAD_GRAYSCALE)
    n=os.path.basename(p)[:-4]
    s=cv2.resize(im,(im.shape[1]//4,im.shape[0]//4),interpolation=cv2.INTER_AREA)
    cv2.imwrite(f'{out}/{n}.png',s)
    print(n,im.shape,s.shape,flush=True)
