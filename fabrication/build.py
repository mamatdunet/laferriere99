# Reconstruit l'orthomosaique de La Ferriere (IGN, 15 mars 1999) et sa pyramide de tuiles.
import os, sys, json, time, functools, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np, cv2
cv2.setNumThreads(4)
P = json.load(open('params.json'))
OUT = os.environ.get('OUT', 'public'); SRC = os.environ.get('SRC', '/tmp/pva'); LIMIT = int(os.environ.get('LIMIT', '0'))
os.makedirs(SRC, exist_ok=True); os.makedirs(OUT, exist_ok=True)
N = len(P['cams']); NAMES = [P['n0'] + i for i in range(N)]
FPX, CX, CY = P['K']; ORG = np.array(P['org']); CAMS = np.array(P['cams'])
W0, H0 = 11322, 12185
RES = 0.085; X0, Y1 = 367600.0, 6634700.0; TS = 2048; NT = 30; NZ = 6
DX0, DY0, DX1, DY1 = 367000.0, 6629000.0, 373500.0, 6635500.0

def fetch(url, dst, tries=4):
    if os.path.exists(dst) and os.path.getsize(dst) > 1000: return
    for k in range(tries):
        try:
            urllib.request.urlretrieve(url, dst + '.part'); os.replace(dst + '.part', dst); return
        except Exception as e:
            print('retry', url, e, flush=True); time.sleep(3 * (k + 1))
    raise SystemExit('telechargement impossible: ' + url)

t0 = time.time()
urls = [('https://data.geopf.fr/telechargement/download/pva/N99000071/IGNF_PVA_1-0__1999-03-15__CN99000071_1999_CDP9777_%d.tif' % n, '%s/%d.tif' % (SRC, n)) for n in NAMES]
urls.append(('https://data.geopf.fr/wms-r/wms?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&LAYERS=ELEVATION.ELEVATIONGRIDCOVERAGE.HIGHRES&STYLES=&CRS=EPSG:2154&BBOX=%s,%s,%s,%s&WIDTH=1300&HEIGHT=1300&FORMAT=image/geotiff' % (DX0, DY0, DX1, DY1), SRC + '/dem.tif'))
urls.append(('https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.js', OUT + '/leaflet.js'))
with ThreadPoolExecutor(4) as ex: list(ex.map(lambda a: fetch(*a), urls))
print('sources ok', round(time.time() - t0), 's', flush=True)

DEM = cv2.imread(SRC + '/dem.tif', cv2.IMREAD_UNCHANGED)
if DEM is None or DEM.shape != (1300, 1300):
    DEM = np.frombuffer(open(SRC + '/dem.tif', 'rb').read()[-1300 * 1300 * 4:], '<f4').reshape(1300, 1300)
DEM = np.asarray(DEM, np.float32); assert DEM.shape == (1300, 1300) and 40 < DEM.mean() < 130, (DEM.shape, DEM.mean())

def demz(X, Y):
    r = np.clip((DY1 - Y) / 5.0 - 0.5, 0, 1298.999); c = np.clip((X - DX0) / 5.0 - 0.5, 0, 1298.999)
    r0 = r.astype(int); c0 = c.astype(int); fr = r - r0; fc = c - c0
    return (DEM[r0, c0] * (1 - fr) * (1 - fc) + DEM[r0, c0 + 1] * (1 - fr) * fc + DEM[r0 + 1, c0] * fr * (1 - fc) + DEM[r0 + 1, c0 + 1] * fr * fc)

ROT = [cv2.Rodrigues(c[:3])[0] for c in CAMS]
def project(i, Pw):
    d = (Pw - CAMS[i, 3:6]) @ ROT[i].T
    return CX + FPX * d[:, 0] / d[:, 2], CY + FPX * d[:, 1] / d[:, 2]

def footprint(i):
    out = []
    for u, v in ((250, 1070), (10900, 1070), (10900, 11790), (250, 11790)):
        ray = ROT[i].T @ np.array([(u - CX) / FPX, (v - CY) / FPX, 1.0]); s = (90 - CAMS[i, 5]) / ray[2]
        out.append(CAMS[i, 3:5] + s * ray[:2] + ORG[:2])
    return np.array(out)
FOOT = [footprint(i) for i in range(N)]

yy, xx = np.mgrid[0:305, 0:283]; fx = (xx - CX / 40) / 140.0; fy = (yy - CY / 40) / 140.0; r2 = fx * fx + fy * fy
BAS = np.stack([np.ones_like(fx), fx, fy, fx * fx, fx * fy, fy * fy, r2 * r2], -1)
FF = []
for c in P['ff']:
    den = BAS @ np.array(c); FF.append(np.clip(np.where(den > 0.4, 1 / np.maximum(den, 0.4), 2.0), 0.6, 2.0).astype(np.float32))

def maps(i, bx, by):
    step = 8; g = TS // step + 2
    gx = X0 + (bx + np.arange(g) * step + 0.5) * RES; gy = Y1 - (by + np.arange(g) * step + 0.5) * RES
    GX, GY = np.meshgrid(gx, gy); Z = demz(GX.ravel(), GY.ravel())
    u, v = project(i, np.c_[GX.ravel() - ORG[0], GY.ravel() - ORG[1], Z])
    M = np.float32([[step, 0, 0], [0, step, 0]])
    return (cv2.warpAffine(u.reshape(g, g).astype(np.float32), M, (TS, TS), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE),
            cv2.warpAffine(v.reshape(g, g).astype(np.float32), M, (TS, TS), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))

@functools.lru_cache(maxsize=8)
def load(i):
    im = cv2.imread('%s/%d.tif' % (SRC, NAMES[i]), cv2.IMREAD_GRAYSCALE); assert im is not None and im.shape == (H0, W0), NAMES[i]
    return im

def render(bx, by, band=24.0):
    bb = (X0 + bx * RES, Y1 - (by + TS) * RES, X0 + (bx + TS) * RES, Y1 - by * RES); L = []
    for i, f in enumerate(FOOT):
        if not (f[:, 0].max() > bb[0] and f[:, 0].min() < bb[2] and f[:, 1].max() > bb[1] and f[:, 1].min() < bb[3]): continue
        mx, my = maps(i, bx, by); a, b, c, d = P['fr'][i]
        valid = (mx > a + 200) & (mx < b - 200) & (my > c + 200) & (my < d - 200)
        if not valid.any(): continue
        nd = np.hypot(mx - (a + b) / 2, my - (c + d) / 2); mk = P['mk'][i]
        if mk: nd = nd + np.clip((mk[2] + 60 - np.hypot(mx - mk[0], my - mk[1])) / 20, 0, 1) * 4000
        L.append((i, mx, my, valid, nd))
    if not L: return None, None
    ndmin = np.full((TS, TS), 1e9, np.float32)
    for i, mx, my, valid, nd in L: ndmin = np.where(valid, np.minimum(ndmin, nd), ndmin)
    acc = np.zeros((TS, TS), np.float32); ws = np.zeros((TS, TS), np.float32)
    for i, mx, my, valid, nd in L:
        wt = np.clip(1 - (nd - ndmin) / band, 0, 1) * valid
        if wt.max() <= 0: continue
        o = cv2.remap(load(i), mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        g = cv2.remap(FF[P['grp'][i]], mx / 40, my / 40, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        acc += wt * o.astype(np.float32) * (g * P['gain'][i]); ws += wt
    cov = ws > 0
    if not cov.any(): return None, None
    out = np.zeros((TS, TS), np.uint8); out[cov] = np.clip(acc[cov] / ws[cov] + 0.5, 1, 255).astype(np.uint8)
    return out, cov

IDX = {}
def save(z, x, y, img, cov):
    d = '%s/tiles/%d/%d' % (OUT, z, x); os.makedirs(d, exist_ok=True)
    if cov.all(): cv2.imwrite('%s/%d.jpg' % (d, y), img, [cv2.IMWRITE_JPEG_QUALITY, 92]); IDX['%d/%d/%d' % (z, x, y)] = 0
    else: cv2.imwrite('%s/%d.webp' % (d, y), cv2.merge([img, img, img, (cov * 255).astype(np.uint8)]), [cv2.IMWRITE_WEBP_QUALITY, 92]); IDX['%d/%d/%d' % (z, x, y)] = 1

def read(z, x, y):
    k = '%d/%d/%d' % (z, x, y); p = '%s/tiles/%s' % (OUT, k)
    if IDX[k] == 0: return cv2.imread(p + '.jpg', 0), np.full((TS, TS), 255, np.uint8)
    im = cv2.imread(p + '.webp', cv2.IMREAD_UNCHANGED); return im[:, :, 0], im[:, :, 3]

blocks = [(x, y) for y in range(NT) for x in range(NT)]
blocks.sort(key=lambda b: ((b[0] * 0.42 + b[1] * 0.9) // 6, b[0]))
if LIMIT: blocks = [b for b in blocks if 14 <= b[0] <= 15 and 11 <= b[1] <= 12][:LIMIT]
nb = 0
for x, y in blocks:
    o, c = render(x * TS, y * TS)
    if o is None: continue
    save(NZ, x, y, o, c); nb += 1
    if nb % 40 == 0: print('tuiles', nb, round(time.time() - t0), 's', flush=True)
print('rendu ok', nb, round(time.time() - t0), 's', flush=True)

for z in range(NZ - 1, -1, -1):
    kids = [tuple(map(int, k.split('/')[1:])) for k in list(IDX) if k.startswith('%d/' % (z + 1))]
    for px, py in sorted({(x // 2, y // 2) for x, y in kids}):
        g = np.zeros((2 * TS, 2 * TS), np.uint8); a = np.zeros((2 * TS, 2 * TS), np.uint8)
        for dx in (0, 1):
            for dy in (0, 1):
                if '%d/%d/%d' % (z + 1, 2 * px + dx, 2 * py + dy) in IDX:
                    im, al = read(z + 1, 2 * px + dx, 2 * py + dy)
                    g[dy * TS:(dy + 1) * TS, dx * TS:(dx + 1) * TS] = im; a[dy * TS:(dy + 1) * TS, dx * TS:(dx + 1) * TS] = al
        gf = cv2.resize(g.astype(np.float32) * (a > 0), (TS, TS), interpolation=cv2.INTER_AREA)
        af = cv2.resize((a > 0).astype(np.float32), (TS, TS), interpolation=cv2.INTER_AREA)
        cov = af > 0.5
        if not cov.any(): continue
        img = np.zeros((TS, TS), np.uint8); img[cov] = np.clip(gf[cov] / af[cov] + 0.5, 1, 255)
        save(z, px, py, img, cov)
open(OUT + '/tiles.js', 'w').write('window.TILES=' + json.dumps(IDX, separators=(',', ':')) + ';')
import shutil; shutil.copy('index.html', OUT + '/index.html')
size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(OUT) for f in fs)
print('termine', len(IDX), 'tuiles', round(size / 2 ** 20), 'Mio', round(time.time() - t0), 's', flush=True)
