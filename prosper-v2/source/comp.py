"""Camera + water: backscatter haze, soft bloom, marine snow, sensor.  usage: comp.py in.exr out.png view"""
import OpenEXR, numpy as np, sys, json
from scipy.ndimage import gaussian_filter, zoom, shift
from PIL import Image, ImageDraw, ImageFont
src, out, view = sys.argv[1:4]; rng = np.random.default_rng(11); ch = {k: v.pixels for p in OpenEXR.File(src).parts for k, v in p.channels.items()}; J = json.load(open(src+'.json')); C = ch['ViewLayer.Combined'].astype(np.float32); rgb, a = C[..., :3], C[..., 3:]; Z = ch['ViewLayer.Depth.Z']; E = ch['ViewLayer.Emission'][..., :3]; berm = (ch['ViewLayer.Object Index.X'] > 4.5)[..., None]
H, W = Z.shape; S = W/2560; yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); u, v = xx/W, yy/H
if view.startswith(('ref_', 'bermuda', 'cmp_')):                                       # clean sheet: no water, flat paper
    bg = np.array([.60, .62, .63])*(1-.10*((u-.5)**2+(v-.5)**2))[..., None]; x = rgb*1.05+bg*(1-a); x = np.clip(x, 0, 1); x = np.where(x < .0031308, x*12.92, 1.055*x**(1/2.4)-.055); im = Image.fromarray((x*255+.5).astype(np.uint8))
    if view in ('ref_side', 'ref_top'):
        dr = ImageDraw.Draw(im); f = ImageFont.truetype('/usr/share/fonts/opentype/inter/Inter-Regular.otf', int(27*S)); x0, x1 = J['l'][0]*W, J['r'][0]*W; y = H*.93; col = (40, 46, 50); lw = max(1, round(2*S)); dr.line([(x0, y), (x1, y)], fill=col, width=lw); [dr.line([(x0+(x1-x0)*m/19.5, y-(13 if m in (0, 19.5) else 5)*S), (x0+(x1-x0)*m/19.5, y)], fill=col, width=lw) for m in list(range(20))+[19.5]]; dr.text(((x0+x1)/2-dr.textlength('19.5 m', font=f)/2, y+8*S), '19.5 m', font=f, fill=col)
    if view.startswith('cmp_'):
        dr = ImageDraw.Draw(im); F = lambda s_, w_='Regular': ImageFont.truetype(f'/usr/share/fonts/opentype/inter/Inter-{w_}.otf', int(s_*S)); ppm = W/22.5; col = (40, 46, 50); cy = H/2; yw = (lambda z: cy-(z+2.9)*ppm) if view == 'cmp_side' else (lambda y_: cy-(y_+4.3)*ppm); X = lambda m: W/2+m*ppm
        for nm, sub, L0, L1, y0, ty in (('Prosper V2.3', '19.5 m, 37.5 t', -9.75, 9.75, -3.75 if view == 'cmp_side' else -3.15, 3.1 if view == 'cmp_side' else 2.9), ('Bermuda', '14 m, 45 t', -4.25, 9.75, -9.85 if view == 'cmp_side' else -12.1, -5.5 if view == 'cmp_side' else -6.2)):
            yb = yw(y0); dr.line([(X(L0), yb), (X(L1), yb)], fill=col, width=max(1, round(2*S))); [dr.line([(X(m), yb-(13 if m in (L0, L1) else 5)*S), (X(m), yb)], fill=col, width=max(1, round(2*S))) for m in [L0+k for k in range(int(L1-L0)+1)]+[L1]]
            dr.text((X(-10.6), yw(ty)), nm, font=F(44, 'SemiBold'), fill=col); dr.text((X(-10.6), yw(ty)+56*S), sub, font=F(28), fill=col)
    im.save(out); print(out, im.size); sys.exit()
def cloud(f0): return sum(zoom(rng.normal(size=(int(4*f)+3, int(9*f)+3)), (H/(int(4*f)+3), W/(int(9*f)+3)), order=3)[:H, :W]/f for f in (f0, f0*2, f0*4))
beam = np.exp(-((u-.42)/.42)**2-((v-.05)/.75)**2)*(1+.10*cloud(1)).clip(.4, 1.6); water = np.array([.0011, .0036, .0078])*(1.15-.6*v)[..., None]+np.array([.0030, .0098, .0205])*beam[..., None]       # lamp light scattered back by the water itself
near = {'faceoff': 31, 'hero': 20, 'scale': 44, 'eye': 4, 'arms': 7, 'quarter': 14, 'decoy': 5, 'hooks': 2.5, 'club': 2.5, 'mantle': 7}[view]; d = np.clip(np.where(Z > 1e4, 0, Z)-near, 0, 300); att = np.exp(-d[..., None]*np.array([.034, .018, .014])); scat = 1-np.exp(-d*.045)[..., None]
img = rgb*att+water*1.25*scat*a+water*(1-a)
if view == 'scale': img = np.where(berm, water*1.5*a+np.array([.0012, .0038, .0068]), img)
def blur(x, s):
    k = max(1, int(s/4)); y = np.stack([gaussian_filter(x[::k, ::k, c], s/k) for c in range(3)], -1); return y if k == 1 else np.stack([np.asarray(Image.fromarray(y[..., c].astype(np.float32)).resize((W, H), Image.BICUBIC)) for c in range(3)], -1)
e = np.clip(E, 0, 12); img = img+.22*blur(e, 2.5*S)+.16*blur(e, 9*S)+.13*blur(e, 38*S)+.12*blur(e, 120*S); img = .90*img+.10*blur(img, 7*S)+.035*blur(img, 60*S)                                      # water softens everything a little
lit = blur(np.repeat(img.mean(-1, keepdims=True), 3, -1), 150*S)[..., 0]; lit = lit/(lit.max()+1e-6); snow = np.zeros((H, W), np.float32)
for cnt, r0, r1, gn in ((1500, .55, 1.15, .050), (230, 1.1, 2.4, .045), (26, 7, 24, .0065)):
    for _ in range(int(cnt*H*W/(1100*2560)/S**2)):
        x, y, r = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(r0, r1)*max(S, .5); R = int(r*2)+2; x0, x1, y0, y1 = max(0, int(x)-R), min(W, int(x)+R+1), max(0, int(y)-R), min(H, int(y)+R+1); q = np.hypot(xx[y0:y1, x0:x1]-x, (yy[y0:y1, x0:x1]-y)*rng.uniform(.8, 1.25)); snow[y0:y1, x0:x1] += gn*rng.uniform(.1, 1)**2.2*np.clip((r-q)/max(.8, r*.5)+.5, 0, 1)
img = img+snow[..., None]*np.array([.72, .88, 1.])*(.18+.5*beam+.9*lit)[..., None]; img *= (1-.45*np.clip(np.hypot((u-.48)/.74, (v-.5)/.86), 0, 1.3)**2.4)[..., None]*{'faceoff': 1.9, 'hero': 1.62, 'scale': 1.9}.get(view, 1.6)
x = np.clip(img, 0, None); x = (x*(2.51*x+.03))/(x*(2.43*x+.59)+.14); x = np.clip(x, 0, 1); l = x.mean(-1, keepdims=True); x = np.clip(l+(x-l)*.90, 0, 1); x = np.where(x < .0031308, x*12.92, 1.055*x**(1/2.4)-.055)
for c, k in ((0, 1.00045), (2, .99955)): x[..., c] = zoom(np.pad(x[..., c], 4, mode='edge'), 1, order=1)[4:-4, 4:-4] if W < 1600 else np.asarray(Image.fromarray(x[..., c].astype(np.float32)).transform((W, H), Image.AFFINE, (1/k, 0, W/2*(1-1/k), 0, 1/k, H/2*(1-1/k)), Image.BICUBIC))
n = gaussian_filter(rng.normal(size=(H, W, 3)), (.6, .6, 0)); x = x+n/n.std()*(.011*(1-.5*l)); im = Image.fromarray((np.clip(x, 0, 1)*255+.5).astype(np.uint8))
if view in ('hero', 'scale', 'faceoff'):
    ov = Image.new('RGBA', (W, H), (0, 0, 0, 0)); dr = ImageDraw.Draw(ov); f = ImageFont.truetype('/usr/share/fonts/opentype/inter/Inter-Regular.otf', int(27*S)); x0, x1 = J['l'][0]*W, J['r'][0]*W; y = H*(.925 if view == 'hero' else .84); col = (206, 218, 224, 205); lw = max(1, round(2*S)); dr.line([(x0, y), (x1, y)], fill=col, width=lw)
    for m in list(range(0, 20))+[19.5]: px = x0+(x1-x0)*m/19.5; t = 13 if m in (0, 19.5) else (8 if m % 5 == 0 else 4); dr.line([(px, y-t*S), (px, y)], fill=col, width=lw)
    s = '19.5 m'; dr.text(((x0+x1)/2-dr.textlength(s, font=f)/2, y+11*S), s, font=f, fill=col); im = Image.alpha_composite(im.convert('RGBA'), ov).convert('RGB')
im.save(out); print(out, im.size)
