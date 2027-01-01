"""Prosper V2 - anatomy + painted skin (numpy), modelled on ROV footage of Taningia / Octopoteuthis /
Dosidicus and on preserved Mesonychoteuthis.   usage: geo.py outdir [quality=1.0] [tex=4096]
+X mantle tip (right), -X arm tips (left), -Y viewer, +Z up, 1 unit = 1 m."""
import numpy as np, sys, os
import scipy.fft as sf
from concurrent.futures import ThreadPoolExecutor
from scipy.interpolate import PchipInterpolator, CubicSpline
from scipy.ndimage import map_coordinates, gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree
from PIL import Image
OUT = sys.argv[1]; Q = float(sys.argv[2]) if len(sys.argv) > 2 else 1.; TX = int(sys.argv[3]) if len(sys.argv) > 3 else 4096
os.makedirs(OUT, exist_ok=True); rng = np.random.default_rng(23); TOTAL, NB, NF = 19.5, 12, 8
q = lambda n: max(4, int(round(n*Q)))
nrm = lambda v: v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
def smooth(a, b, x): t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)
def mix(a, b, t): return a+(b-a)*t
wrap = lambda a: np.angle(np.exp(1j*a))
class Noise:
    def __init__(s, f, n=26): s.k = nrm(rng.normal(size=(n, 3)))*f*rng.uniform(.55, 1.6, (n, 1)); s.p = rng.uniform(0, 6.28, n)
    def __call__(s, P): return np.sin(P@s.k.T+s.p).sum(-1)/np.sqrt(len(s.p)/2)
n_big, n_mid, n_sml, n_lump = Noise(1.1), Noise(3.2), Noise(9.), Noise(2.0)

# ================= macro pigment (linear RGB) =================
BACK, FLANK, WARM, BELLY = (np.array(c) for c in ([.0135, .0032, .0048], [.056, .0092, .0115], [.125, .0215, .0205], [.33, .195, .185]))
def pigment(P, up, pale=0.):
    b = .6*n_big(P)+.35*n_mid(P)+.14*n_sml(P)
    c = mix(FLANK, BACK, smooth(-.35, .85, up*1.05+.08+b*.40)[..., None]); c = mix(c, WARM, (smooth(.35, 1.5, -b-.35*up)*.7)[..., None])
    return mix(c, BELLY*(1+.07*n_sml(P))[..., None], smooth(.10, -.66, up+.19*b-pale)[..., None])

# ================= mesh store =================
class Mesh:
    def __init__(s): s.d = {k: [] for k in 'V F UV C B W'.split()}; s.n = 0
    def add(s, V, F, uv, C, B, W):
        n = len(V); d = s.d; d['V'].append(V); d['F'].append(F+s.n); d['UV'].append(uv); d['C'].append(np.broadcast_to(C, (n, 3)).copy())
        d['B'].append(np.broadcast_to(B, (n, 4)).copy()); d['W'].append(np.broadcast_to(W, (n, 4)).copy()); s.n += n
PARTS = ['mantle', 'fins', 'head', 'arms', 'web', 'sucker', 'hook', 'photophore', 'eye', 'beak', 'lips', 'decoy_arm', 'decoy_web', 'decoy_sucker', 'decoy_hook', 'decoy_photophore', 'decoy_lips']
M = {k: Mesh() for k in PARTS}
def grid(nu, nv, closed=False):
    i = np.arange(nu if closed else nu-1); j = np.arange(nv-1); I, J = (x.ravel() for x in np.meshgrid(i, j)); I2 = (I+1) % nu
    F = np.stack([J*nu+I, J*nu+I2, (J+1)*nu+I2, (J+1)*nu+I], 1); du, dv = 1/(nu if closed else nu-1), 1/(nv-1)
    uv = np.stack([np.stack([I*du, J*dv], 1), np.stack([(I+1)*du, J*dv], 1), np.stack([(I+1)*du, (J+1)*dv], 1), np.stack([I*du, (J+1)*dv], 1)], 1); return F, uv
def outward(V, F, uv, ref):
    """make winding face away from ref points"""
    a = V[F]; n = np.cross(a[:, 2]-a[:, 0], a[:, 3]-a[:, 1]); s = (n*(a.mean(1)-ref[F].mean(1))).sum(1).sum()
    return (F, uv) if s > 0 else (F[:, ::-1], uv[:, ::-1])
BONES = []
def bone(n, h, t, p): BONES.append((n, np.array(h, float), np.array(t, float), p)); return len(BONES)-1
b_root = bone('root', (1.5, 0, 0), (2.2, 0, 0), -1); b_mantle = bone('mantle', (2.2, 0, 0), (9.4, 0, 0), b_root); b_head = bone('head', (1.5, 0, 0), (.4, 0, 0), b_root)
rigid = lambda b: (np.array([b, 0, 0, 0]), np.array([1., 0, 0, 0]))

# ================= mantle: a soft muscular sac =================
zc = PchipInterpolator([-1, 0, 1.8, 4, 6.5, 9.8], [0, 0, .02, .10, .06, -.10])
mr = PchipInterpolator([1.8, 2.15, 2.8, 3.7, 4.7, 5.7, 6.7, 7.7, 8.6, 9.3, 9.75], [1.190, 1.345, 1.55, 1.64, 1.60, 1.45, 1.18, .83, .47, .20, .02])
X0, X1 = 1.8, 9.75
def slack(x, phi):
    w = .75*np.sin(2*phi+.9*x)+.45*np.sin(3*phi-1.7*x+1); w2 = 1.1*np.sin(3*phi+1.3*x+2)+.5*np.sin(5*phi-2.3*x)
    g = smooth(2.0, 3.0, x)*smooth(9.2, 7.6, x)*(.45+.55*smooth(.75, -.35, np.cos(phi)))
    return g*(.046*(np.abs(np.sin(6*phi+.50*x+w))**.55-.75)+.017*(np.abs(np.sin(13*phi-.9*x+w2))**.6-.73)+.012*np.sin(7.5*x+1.6*np.sin(3*phi+x))*np.sin(4*phi+.6*x))
def mantle_pt(x, phi, off=0.):
    r = mr(np.clip(x, X0, X1)); near = smooth(4.2, 1.8, x)
    r = r*(1+.016*np.sin(3*phi+x*1.1)+.012*np.sin(5*phi-x*1.9+1)+.010*np.sin(2.3*x+2*phi))             # flaccid muscle
    r = r+near*(.022*np.sin(7*phi+.6)+.014*np.sin(11*phi+2.))                                             # slack lip folds
    r = r-.10*np.exp(-(wrap(phi-np.pi)/.5)**2)*smooth(3.2, 1.8, x)*-1+.045*np.exp(-(wrap(phi)/.13)**2)*smooth(2, 3.4, x)*smooth(9.5, 7.5, x)
    xx = x-.34*np.exp(-(wrap(phi)/.45)**2)*near+.13*np.exp(-(wrap(phi-np.pi)/.55)**2)*near+.035*np.sin(3*phi+1)*near
    r = r+1.9*slack(x, phi)+off-.030*np.exp(-np.clip(x-X0, 0, 9)/.07); return np.stack([xx, -np.sin(phi)*r*.97, np.cos(phi)*r+zc(x)], -1)
nu, nv = q(440), q(340)
inner = [(.70, -.16), (.45, -.13), (.25, -.105), (.12, -.092), (.05, -.080), (.012, -.066), (-.010, -.048), (-.018, -.028), (-.012, -.010)]
xs = np.concatenate([[X0+a for a, _ in inner], np.linspace(X0, X1, nv)]); off = np.concatenate([[b for _, b in inner], np.zeros(nv)]); ni = len(inner)
ph = np.arange(nu)/nu*2*np.pi; X, PH = (a.ravel() for a in np.meshgrid(xs, ph, indexing='ij')); O_ = np.repeat(off, nu)
V = mantle_pt(X, PH, O_); F, uv = grid(nu, len(xs), True); uv[..., 1] = np.clip((uv[..., 1]*(len(xs)-1)-ni)/(nv-1), 0, 1)
F, uv = outward(V, F, uv, np.stack([X, 0*X, zc(X)], 1)*1.); M['mantle'].add(V, F, uv, np.where(O_ < -.07, .12, 1.)[:, None]*np.ones(3), *rigid(b_mantle))

# ================= fins: broad, thin, folding =================
fspan = PchipInterpolator([0, .05, .15, .32, .50, .68, .84, .95, 1], [0, .55, 1.35, 2.20, 2.55, 2.20, 1.25, .42, .0]); FX = (3.75, 9.70)
def fin_surface(A, B, sgn):
    xr = mix(*FX, A); rr = mr(xr); span = fspan(A); y0 = rr*.93
    near = sgn < 0
    th0 = (-.30 if near else .42); bend = (-.95 if near else .62)                 # near fin folds down toward viewer, far fin lifts
    ang = th0+bend*B**1.35+(.30*np.sin(A*6.2+(.3 if near else 2.4)))*B+.10*np.sin(A*15+1.5)*B**2
    n = 40; t = np.linspace(0, 1, n)[:, None]*B[None]                            # integrate the curl so the membrane keeps its length
    aa = th0+bend*t**1.35+(.30*np.sin(A*6.2+(.3 if near else 2.4)))*t+.10*np.sin(A*15+1.5)*t**2
    dl = span*B/(n-1); cy = ((np.cos(aa[1:])+np.cos(aa[:-1]))/2).sum(0)*dl; cz = ((np.sin(aa[1:])+np.sin(aa[:-1]))/2).sum(0)*dl
    x = xr+.42*span*B**2*(.35-A)*.5+.10*B**2*np.sin(A*9)
    return np.stack([x, sgn*(y0*.80+cy+.12*B*rr), zc(xr)+.34*rr+cz+.018*n_mid(np.stack([xr, span*B, 0*A], -1))*B], -1)
fbones = {}
for sgn, tag in ((-1, 'near'), (1, 'far')):
    fb = [bone(f'fin_{tag}_{i}', (mix(*FX, (i+.5)/NF), sgn*.5, .2), (mix(*FX, (i+.5)/NF), sgn*1.6, .2), b_root) for i in range(NF)]; fbones[sgn] = fb
    na, nb = q(200), q(80); A, B = (a.ravel() for a in np.meshgrid(np.linspace(0, 1, na), np.linspace(0, 1, nb)**.9)); base = fin_surface(A, B, sgn)
    g = base.reshape(nb, na, 3); nn = nrm(np.cross(np.gradient(g, axis=1), np.gradient(g, axis=0))).reshape(-1, 3); nn *= np.sign((nn*[0, 0, 1]).reshape(nb, na, 3)[:3].sum())
    rr = mr(mix(*FX, A)); th = (.15*np.exp(-B*5.)+.055*(1-B)**.8+.0055)*np.minimum(1, rr/.55+.05)*np.clip(np.sin(np.pi*A)*5, 0, 1)**.6; th *= 1+.05*np.sin(A*230)*smooth(0, .2, B)*smooth(1, .8, B)
    th = np.where((B > .9999) | (A < 1e-6) | (A > 1-1e-6), 0, th); k = A*NF-.5; i0 = np.clip(np.floor(k), 0, NF-2).astype(int); f = np.clip(k-i0, 0, 1); wb = smooth(0, .95, B); fb_ = np.array(fb)
    Bn, W = np.stack([fb_[i0], fb_[i0+1], 0*i0+b_root, 0*i0], 1), np.stack([(1-f)*wb, f*wb, 1-wb, 0*f], 1)
    for side in (1, -1):
        V = base+nn*(th*side)[:, None]; F, uv = grid(na, nb); uv[..., 0] = uv[..., 0]; F, uv = outward(V, F, uv, base-nn*side*.2)
        uv = (uv*.985+.0075+np.array([0 if sgn < 0 else 1, 0 if side > 0 else 1]))*.5; M['fins'].add(V, F, uv, np.ones(3), Bn, W)

# ================= arms =================
def spline(pts):
    pts = np.array(pts, float); d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1)**.6)]); C = CubicSpline(d, pts)(np.linspace(0, d[-1], 2000))
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]); s = np.linspace(0, 1, 401); return np.stack([np.interp(s*L[-1], L, C[:, i]) for i in range(3)], 1), L[-1]
S4 = np.linspace(0, 1, 401)
class Arm:
    def __init__(a, name, pts, r0, view, parent, decoy=False, tw=1., cut=1., tent=False):
        a.name, a.decoy, a.r0, a.cut, a.tent = name, decoy, r0, cut, tent; C, a.L = spline(pts)
        wob = gaussian_filter1d(rng.normal(size=(401, 3)), 16, axis=0); wob /= wob.std(); a.C = C+wob*(.050*smooth(.06, .3, S4)*(1-.55*S4))[:, None]                      # nothing alive is a perfect spline
        T = nrm(gaussian_filter1d(np.gradient(a.C, axis=0), 2, axis=0)); a.T = T; inward = nrm(np.array([0, -a.C[30, 1], -a.C[30, 2]])) if not decoy else np.array([0, -.8, .5])
        O = [nrm(inward-T[0]*(inward@T[0]))]
        for i in range(1, 401): O.append(nrm(O[-1]-T[i]*(O[-1]@T[i])))
        O = np.array(O); S = np.cross(T, O); tv = np.array(view, float); ang = np.unwrap(np.arctan2((S*tv).sum(1), (O*tv).sum(1))); ang -= 2*np.pi*np.round(ang[200]/(2*np.pi))
        th = ang*(smooth(.06, .5, S4)*tw if not decoy else 1.)+.22*np.sin(S4*9+len(name)); a.O = O*np.cos(th)[:, None]+S*np.sin(th)[:, None]; a.S = np.cross(T, a.O)
        a.girth = 1+.035*gaussian_filter1d(rng.normal(size=401), 7)/.2; a.tree = cKDTree(a.C); a.bones = []; p = parent
        for i in range(NB): p = bone(f'{name}_{i:02d}', a.at(a.C, i/NB), a.at(a.C, (i+1)/NB), p); a.bones.append(p)
    def at(a, arr, s): s = np.asarray(s, float); x = np.clip(s, 0, 1)*400; i = np.minimum(x.astype(int), 399); f = x-i; f = f[..., None] if arr.ndim > 1 else f; return arr[i]*(1-f)+arr[i+1]*f
    def rad(a, s):
        s = np.asarray(s, float)
        if a.tent: return a.r0*(.56+.44*smooth(.16, 0, s)+.42*smooth(.72, .83, s)*smooth(1.0, .88, s)-.50*smooth(.88, 1., s)**1.3)*a.at(a.girth, s)       # slim elastic stalk, flattened club
        g = mix(.30, 1, s) if a.decoy else s; return a.r0*((1-g)**1.05*.965+.030)*(1+.12*np.exp(-((g-.15)/.12)**2))*a.at(a.girth, s)
    def shape(a, s, th):                      # flat sucker face, rounded flanks, aboral swimming keel
        if a.tent: c = smooth(.72, .82, s); return 1-.10*(1-c)*np.cos(th)**2-.34*c*np.clip(np.cos(th), 0, 1)**2+.22*c*np.exp(-((np.abs(wrap(th))-1.3)/.4)**2)+.25*c*np.exp(-(wrap(th-np.pi)/.4)**2)
        keel = .30*np.exp(-(wrap(th-np.pi)/.36)**2)*smooth(.06, .28, s); return 1+keel-.27*np.clip(np.cos(th), 0, 1)**2+.05*np.exp(-((np.abs(wrap(th))-1.15)/.3)**2)
    def surf(a, s, th, off=0.): r = (a.rad(s)+off)*a.shape(s, th); return a.at(a.C, s)+a.at(a.O, s)*(np.cos(th)*r)[..., None]+a.at(a.S, s)*(np.sin(th)*r)[..., None]
    def normal(a, s, th): return nrm(a.at(a.O, s)*np.cos(th)[..., None]+a.at(a.S, s)*np.sin(th)[..., None])
    def wts(a, s): k = np.asarray(s)*NB-.5; i = np.clip(np.floor(k), 0, NB-2).astype(int); f = np.clip(k-i, 0, 1); b = np.array(a.bones); return np.stack([b[i], b[i+1], 0*i, 0*i], 1), np.stack([1-f, f, 0*f, 0*f], 1)
    def sdf(a, P): d, i = a.tree.query(P); v = P-a.C[i]; th = np.arctan2((v*a.S[i]).sum(1), (v*a.O[i]).sum(1)); s = S4[i]; d = d-a.rad(s)*a.shape(s, th); return d if a.cut >= 1 else np.where(s > a.cut, 9., d)
base = lambda d, r=.52, x=1.0: (x, -np.sin(np.radians(d))*r, np.cos(np.radians(d))*r)
pts = lambda d, *p: [base(d), base(d, .69, .25)]+[tuple(t) for t in p]
# ten limbs: eight arms (third near arm already shed) + two long tentacles with hooked clubs, after Mesonychoteuthis
ARMS = [Arm('arm_I_far', pts(-24, (-1., .52, 1.05), (-2.8, .8, 1.62), (-4.7, 1.0, 2.05), (-6.5, 1.1, 2.0), (-7.9, 1.0, 2.35), (-8.9, .9, 3.05), (-9.1, .85, 3.75)), .40, (-.1, -1, -.3), b_head),
        Arm('arm_II_far', pts(-68, (-1., 1.15, .5), (-2.9, 1.7, .95), (-4.9, 2.0, 1.05), (-6.8, 2.0, .80), (-8.4, 1.8, .95), (-9.6, 1.6, 1.45)), .41, (0, -1, -.2), b_head),
        Arm('arm_III_far', pts(-112, (-1., 1.15, -.55), (-2.8, 1.8, -.90), (-4.7, 2.1, -.85), (-6.5, 2.0, -.45), (-8.0, 1.8, -.60), (-9.1, 1.6, -1.15), (-9.3, 1.5, -1.75)), .43, (0, -1, .2), b_head),
        Arm('arm_IV_far', pts(-156, (-1., .55, -1.15), (-2.6, .95, -1.95), (-4.2, 1.2, -2.55), (-5.7, 1.25, -2.75), (-7.0, 1.1, -3.25), (-7.7, 1.0, -3.95)), .40, (0, -1, .3), b_head),
        Arm('arm_IV_near', pts(156, (-1., -.60, -1.12), (-2.7, -.95, -1.62), (-4.5, -1.05, -1.72), (-6.1, -.95, -1.50), (-7.5, -.8, -1.75), (-8.4, -.75, -2.35), (-8.3, -.8, -2.95), (-7.8, -.82, -2.95)), .43, (0, -.8, .6), b_head, tw=.85),
        Arm('arm_III_near', pts(114, (-.95, -1.08, -.66), (-2.2, -1.58, -.98), (-3.7, -1.85, -1.02), (-5.4, -1.9, -.9), (-7.2, -1.9, -.9), (-8.8, -1.9, -.9)), .45, (0, -.5, .9), b_head, tw=.45, cut=.34),
        Arm('arm_II_near', pts(66, (-.95, -1.08, .72), (-2.6, -1.62, .78), (-4.5, -1.75, .32), (-6.4, -1.5, .10), (-8.1, -1.25, .30), (-9.5, -1.1, .15), (-10.0, -1.05, -.40)), .45, (0, -.8, -.6), b_head, tw=.8),
        # guard arm: coiled between the rostrum and the eye
        Arm('arm_I_near', pts(23, (-1., -.55, 1.18), (-2.7, -1.10, 1.95), (-4.3, -1.75, 2.15), (-5.7, -2.15, 1.55), (-6.15, -2.35, .45), (-5.45, -2.45, -.45), (-4.35, -2.45, -.40), (-3.95, -2.40, .38), (-4.50, -2.35, .85), (-5.0, -2.3, .55)), .42, (-.55, -.70, 0), b_head, tw=.85),
        Arm('arm_T_near', pts(135, (-1., -.78, -.62), (-2.6, -1.05, -.62), (-4.6, -1.15, -.62), (-6.8, -1.45, -.80), (-8.8, -1.75, -.55), (-10.6, -1.7, -.62), (-12.0, -1.45, -.30), (-12.6, -1.35, .05)), .235, (0, -.9, .42), b_head, tw=1., tent=True),
        Arm('arm_T_far', pts(-135, (-1., .55, -.45), (-2.7, .45, .15), (-4.9, .15, .62), (-7.2, -.15, .72), (-9.3, -.35, 1.05), (-11.0, -.35, 1.02), (-12.2, -.3, 1.35), (-12.7, -.25, 1.8)), .235, (0, -.95, -.25), b_head, tw=1., tent=True)]
NA = len(ARMS)
b_decoy = bone('decoy_root', (-9.6, -2.4, -4.0), (-10.2, -2.4, -4.0), b_root)
DECOY = Arm('decoy', [(-9.5, -2.3, -3.75), (-10.3, -2.4, -3.45), (-11.4, -2.5, -3.60), (-12.5, -2.5, -4.10), (-13.5, -2.4, -4.05), (-14.1, -2.3, -3.45), (-13.9, -2.25, -2.95)], .44, (0, -.9, .45), b_decoy, decoy=True)

# ---- implicit soft union: head + arm crown + eye bulge + funnel flow into each other
ER = .69; EC = {s: np.array([1.04, s*.475, .17]) for s in (-1, 1)}; EN = {s: nrm(np.array([-.12, s, .06])) for s in (-1, 1)}
hr = PchipInterpolator([-.55, -.3, .0, .4, .9, 1.4, 1.9, 2.4, 3.0], [.02, .44, .68, .90, 1.05, 1.09, 1.06, 1.00, .92]); FA, FB = np.array([2.7, 0, -.72]), np.array([.80, 0, -1.10])
def d_head(P): r = np.hypot(P[:, 1], P[:, 2]-zc(P[:, 0])*1.); return (r-hr(np.clip(P[:, 0], -.55, 3)))*.94+np.clip(-.55-P[:, 0], 0, 9)
def d_fun(P): t = np.clip(((P-FA)@(FB-FA))/((FB-FA)@(FB-FA)), 0, 1); return np.linalg.norm((P-FA-t[:, None]*(FB-FA))*[1, .86, 1.1], axis=1)-mix(.43, .255, t)
def d_pad(P, s):                                                                     # sunfish-type gel cushion ringing the eye socket
    v = P-EC[s]; h = v@EN[s]; r = np.linalg.norm(v-h[:, None]*EN[s], axis=1); return np.hypot(r-.80, (h-.20)*.9)-.20
def FIELD(P, fun=True):
    k = mix(.045, .125, smooth(-2.6, .2, P[:, 0])); D = [d_head(P)]+[a.sdf(P) for a in ARMS]+[np.linalg.norm(P-EC[s], axis=1)-ER*1.035 for s in (-1, 1)]; D += [d_fun(P)] if fun else []; D += [d_pad(P, s) for s in (-1, 1)]
    D = np.array(D); m = D.min(0); return m-k*np.log(np.exp(-(D-m)/k).sum(0)), D
def weld(P, N, own, dmax=.16, it=7):
    P = P.copy(); act = np.nonzero(P[:, 0] > -3.6)[0]; p, n = P[act], N[act]; d = np.zeros(len(p))
    for _ in range(it):
        q_ = p+n*d[:, None]; f = FIELD(q_)[0]; g = (FIELD(q_+n*3e-3)[0]-f)/3e-3; d = np.clip(d-f/np.clip(g, .30, 1.2), -.01, dmax)
    q_ = p+n*d[:, None]; f, D = FIELD(q_); gap = D[own]-np.delete(D, own, 0).min(0); d = d-.022*smooth(.0, .06, gap)-.05*smooth(-.01, -.06, f); P[act] = p+n*d[:, None]; return P
def crown_up(P, own_up, k):
    """blend to the implicit surface's own normal near the crown"""
    i = np.nonzero(k > 0)[0]; u_ = own_up.copy()
    if len(i): p = P[i]; f = FIELD(p)[0]; g = nrm(np.stack([FIELD(p+np.eye(3)[c]*4e-3)[0]-f for c in range(3)], 1)); u_[i] = mix(own_up[i], g[:, 2], k[i])
    return u_
# ---- head
nh, nx = q(300), q(260); hx = np.linspace(3.0, -.53, nx); X, PH = (a.ravel() for a in np.meshgrid(hx, np.arange(nh)/nh*2*np.pi, indexing='ij')); r = hr(X); H0 = np.stack([X, -np.sin(PH)*r, np.cos(PH)*r+zc(X)], 1); HN = nrm(np.stack([0*X, -np.sin(PH), np.cos(PH)], 1)); V = weld(H0, HN, 0, .30)
V = V+nrm(V-np.stack([X, 0*X, 0*X], 1))*(.008*n_mid(V*1.5)+.004*n_sml(V*1.3))[:, None]; F, uv = grid(nh, nx, True); F, uv = outward(V, F, uv, np.stack([X, 0*X, zc(X)], 1))
LID = lambda t, s: np.radians(44)*(1+.07*np.cos(2*t+.5))*(1-.30*np.clip(np.sin(t+.25*s), 0, 1)**1.3)+np.radians(8)*np.exp(-(wrap(t-(np.pi if s < 0 else 0))/.20)**2)
def polar(P, s):
    n = EN[s]; u = nrm(np.cross([0, 0, 1.], n)); v = np.cross(n, u); d = nrm(P-EC[s]); return np.arccos(np.clip(d@n, -1, 1)), np.arctan2(d@v, d@u), n, u, v
keep = np.ones(len(F), bool)
for s in (-1, 1): po, t, *_ = polar(V, s); keep &= ~((po < LID(t, s)+np.radians(6))[F].any(1) & (np.sign(V[F][..., 1].mean(1)) == s))
HEADGRID = (V.reshape(nx, nh, 3), hx); M['head'].add(V, F[keep], np.stack([uv[keep][..., 0], uv[keep][..., 1]*.74], -1), np.ones(3), *rigid(b_head))
# ---- funnel: outer wall welded to the head, rolled lip, dark bore
nf, nl = q(110), q(120); t = np.linspace(0, 1, nl); ring = np.arange(nf)/nf*2*np.pi; c = FA+(FB-FA)*t[:, None]; rr = mix(.43, .255, t)*(1+.05*np.sin(t*22)*smooth(.5, 1, t)*.35); rr[-3:] *= [1.03, 1.05, 1.03]
V = (c[:, None]+rr[:, None, None]*np.stack([0*ring, -np.sin(ring)*1.16, np.cos(ring)*.91], 1)[None]).reshape(-1, 3); W_ = weld(V, np.tile(np.stack([0*ring, -np.sin(ring), np.cos(ring)], 1), (nl, 1)), NA+3, .10); V = np.where((np.repeat(t, nf) < .93)[:, None], W_, V)
F, uv = grid(nf, nl, True); F, uv = outward(V, F, uv, np.repeat(c, nf, 0)); uv = np.stack([uv[..., 0]*.5, .76+uv[..., 1]*.235], -1); M['head'].add(V, F, uv, np.ones(3), *rigid(b_head))
c2 = np.array([c[-1]]*5)+np.array([[0, 0, 0], [-.012, 0, 0], [.02, 0, 0], [.2, 0, .03], [.5, 0, .07]]); r2 = np.array([rr[-1], rr[-1]*.95, rr[-1]*.88, .2, .14]); V = (c2[:, None]+r2[:, None, None]*np.stack([0*ring, -np.sin(ring)*1.16, np.cos(ring)*.91], 1)[None]).reshape(-1, 3)
F, uv = grid(nf, 5, True); M['lips'].add(V, F, uv, np.repeat([[.20, .07, .06], [.24, .09, .08], [.10, .03, .03], [.012, .004, .005], [.002, .001, .001]], nf, 0), *rigid(b_head))

# ================= eye: black pupil, tarnished-silver iris, plain skin opening =================
ne = q(128)
for s in (-1, 1):
    _, _, n, u, v = polar(np.zeros((1, 3)), s); pol = np.radians(np.concatenate([[.01], np.linspace(2, 75, q(50))])); PO, TH = (a.ravel() for a in np.meshgrid(pol, np.arange(ne)/ne*2*np.pi, indexing='ij'))
    D = np.cos(PO)[:, None]*n+np.sin(PO)[:, None]*(np.cos(TH)[:, None]*u+np.sin(TH)[:, None]*v); V = EC[s]+D*ER; F, uv = grid(ne, len(pol), True); rr_ = PO/np.radians(80)*.5; uv = np.stack([.5+rr_*np.cos(TH), .5+rr_*np.sin(TH)], 1)[F]
    a = V[F]; fl = (np.cross(a[:, 2]-a[:, 0], a[:, 3]-a[:, 1])*(a.mean(1)-EC[s])).sum() < 0; M['eye'].add(V, F[:, ::-1] if fl else F, uv[:, ::-1] if fl else uv, np.ones(3), *rigid(b_head))
    nk = q(40); K, TH = (a.ravel() for a in np.meshgrid(np.linspace(0, 1, nk), np.arange(ne)/ne*2*np.pi, indexing='ij')); PO = LID(TH, s)+K*np.radians(21); D = np.cos(PO)[:, None]*n+np.sin(PO)[:, None]*(np.cos(TH)[:, None]*u+np.sin(TH)[:, None]*v); rr_ = np.full(len(D), ER*1.03)
    for _ in range(6): rr_ = rr_-np.clip(FIELD(EC[s]+D*rr_[:, None])[0], -.05, .05)
    R = mix(ER*(1.004+.055*np.sin(np.pi*np.clip(K/.36, 0, 1))), rr_, smooth(.05, .36, K))+.006*smooth(.1, .4, K)*smooth(1., .7, K)+(.007*np.sin(K*30+.6*np.sin(TH*3))+.004*np.sin(TH*19+K*9))*smooth(.05, .25, K)*smooth(.8, .4, K)-.030*smooth(.74, 1., K); V = EC[s]+D*R[:, None]
    F, uv = grid(ne, nk, True); F, uv = outward(V, F, uv, np.tile(EC[s], (len(V), 1))); pu = np.arctan2(-V[:, 1], V[:, 2]-zc(V[:, 0])) % (2*np.pi)/(2*np.pi); uv = np.stack([pu, (3.0-V[:, 0])/3.53*.74], 1)[F]; M['head'].add(V, F, uv, np.ones(3), *rigid(b_head))

# ================= beak: black hooked halves set in a white muscular ball =================
BY, BZ = -.16, .0
def beak(sign, L, W, H, hook, cx):
    n1, n2 = q(50), q(36); T, U = (a.ravel() for a in np.meshgrid(np.linspace(0, 1, n1), np.linspace(-1, 1, n2), indexing='ij')); wid = W*(1-T**1.7)**.8+.004; hgt = H*(1-T**2.1)**.75+.004
    V = np.stack([cx-L*T+.10*U**2*(1-T), wid*np.sin(U*np.pi/2)+BY, sign*hgt*np.cos(U*np.pi/2)**.8-sign*hook*T**2.4+BZ], 1); c = mix(np.array([.10, .035, .014]), np.array([.005, .0032, .003]), smooth(.02, .4, T)[:, None]); F, uv = grid(n2, n1); ref = np.stack([cx-L*T*.5, 0*T+BY, 0*T+BZ-sign*.1], 1); F, uv = outward(V, F, uv, ref); M['beak'].add(V, F, uv, c, *rigid(b_head))
beak(1, 1.02, .29, .34, .30, -.54); beak(-1, .78, .31, .29, .10, -.52)
n1, n2 = q(60), q(40); A_, B_ = (a.ravel() for a in np.meshgrid(np.arange(n1)/n1*2*np.pi, np.linspace(0, 1, n2))); rb = np.sin(B_*np.pi*.80+.02)*.50*(1+.035*np.sin(A_*13)*smooth(.5, .9, B_)); V = np.stack([-.10-.52*(1-np.cos(B_*np.pi*.80))*.62, np.sin(A_)*rb+BY*.9, np.cos(A_)*rb+BZ], 1)
F, uv = grid(n1, n2, True); F, uv = outward(V, F, uv, np.tile([-.35, BY, BZ], (len(V), 1))); M['lips'].add(V, F, uv, mix(np.array([.17, .055, .050]), np.array([.40, .235, .215]), smooth(.35, .8, B_)[:, None])*mix(1, .35, smooth(.90, 1., B_))[:, None], *rigid(b_head))

# ================= arm surfaces, webs, suckers, hooks, photophores =================
def pale_oral(th): return smooth(1.12, .86, np.abs(wrap(th)))
def frames(a, L): P = a.surf(L[:, 0], L[:, 1]); N = a.normal(L[:, 0], L[:, 1]); T = a.at(a.T, L[:, 0]); T = nrm(T-N*(T*N).sum(1, keepdims=True)); return P, N, T, np.cross(N, T)
def inst(mesh, a, L, prof, col, seg, size, tilt=0., squash=0., teeth=()):
    """small lathed organs, each with its own lean, squash and tint - never copies"""
    if not len(L): return
    P, N, T, B = frames(a, L); n = len(P); lean = rng.normal(0, 1, (n, 2))*tilt; N = nrm(N+T*lean[:, :1]+B*lean[:, 1:]); T = nrm(T-N*(T*N).sum(1, keepdims=True)); B = np.cross(N, T); prof = np.array(prof, float); m = len(prof); an = np.arange(seg)/seg*2*np.pi
    R, H, A = np.repeat(prof[:, 0], seg), np.repeat(prof[:, 1], seg), np.tile(an, m); e = 1+rng.normal(0, 1, (n, 1))*squash
    for r_, up_, in_ in teeth: k = slice(r_*seg, (r_+1)*seg); alt = np.arange(seg) % 2; H[k] += up_*alt; R[k] -= in_*alt
    wv = 1+.05*np.sin(A*3+rng.uniform(0, 6, (n, 1)))
    V = P[:, None]+size[:, None, None]*((R*np.cos(A)*e*wv)[..., None]*T[:, None]+(R*np.sin(A)/e*wv)[..., None]*B[:, None]+H[None, :, None]*N[:, None]); F, uv = grid(seg, m, True)
    F0, uv0 = F, uv; a0 = V[0][F]; c0 = P[0]+N[0]*size[0]*prof[:, 1].mean()
    if (np.cross(a0[:, 2]-a0[:, 0], a0[:, 3]-a0[:, 1])*(a0.mean(1)-c0)).sum() < 0: F0, uv0 = F[:, ::-1], uv[:, ::-1]
    F = (F0[None]+(np.arange(n)*seg*m)[:, None, None]).reshape(-1, 4); C = np.repeat(np.array(col, float), seg, 0)[None]*rng.uniform(.72, 1.18, (n, 1, 1)); b, w = a.wts(L[:, 0]); mesh.add(V.reshape(-1, 3), F, np.tile(uv0, (n, 1, 1)), C.reshape(-1, 3), np.repeat(b, seg*m, 0), np.repeat(w, seg*m, 0))
def build(a, ai):
    pre = 'decoy_' if a.decoy else ''; ns, nt = q(520 if not a.decoy else 300), q(64); cut = a.cut; ss = np.linspace(0, cut, ns); S, TH = (x.ravel() for x in np.meshgrid(ss, np.arange(nt)/nt*2*np.pi, indexing='ij')); V = a.surf(S, TH); N = a.normal(S, TH); r = a.rad(S)
    V = V+N*(r*(.022*n_lump(V*2.2)+.012*n_sml(V*1.6)))[:, None]                                            # muscle under loose skin
    if not a.decoy: V = weld(V, N, 1+ai)
    a.G = V.reshape(ns, nt, 3)
    ends = ([(0., -1)] if a.decoy else [])+([(cut, 1)] if cut < 1 else []); tear = lambda t: .16*np.sin(t*2+1)+.11*np.sin(t*5+.5)+.06*np.sin(t*11)
    for e, sg in ends: V = V+a.at(a.T, S)*(r*tear(TH)*smooth(.05, 0, np.abs(S-e))*1.)[:, None]
    F, uv = grid(nt, ns, True); F, uv = outward(V, F, uv, a.at(a.C, S)); uv = np.stack([(ai+uv[..., 0]*.985+.0075)/NA, uv[..., 1]*cut], -1) if not a.decoy else uv; M[pre+'arm' if a.decoy else 'arms'].add(V, F, uv, np.ones(3), *a.wts(S))
    for e, sg in ends:                                                                                     # torn cross-section: pale muscle, axial nerve
        K, T2 = (x.ravel() for x in np.meshgrid(np.linspace(0, 1, 14), np.arange(nt)/nt*2*np.pi, indexing='ij')); Sx = np.full(len(K), e); td = a.at(a.T, Sx)*sg; rr = float(a.rad(e)); rim = a.surf(Sx, T2)+a.at(a.T, Sx)*(rr*tear(T2))[:, None]
        V = mix(rim, a.at(a.C, Sx), K[:, None])+td*(rr*(.13*np.sin(K*np.pi*1.4)+.05*np.sin(T2*9+K*14)*K*(1-K)*4+.10*np.exp(-((K-1)/.16)**2)))[:, None]; F, uv = grid(nt, 14, True); F, uv = outward(V, F, uv, a.at(a.C, Sx)-td*.5)
        c = mix(np.array([.15, .035, .036]), np.array([.34, .165, .150]), smooth(0, .18, K)[:, None])*(1+.10*np.sin(T2*26))[:, None]; c = mix(c, np.array([.50, .38, .34]), smooth(.80, .9, K)[:, None]); M[pre+'lips'].add(V, F, uv, c, *a.wts(Sx))
    # protective membranes: thin scalloped skirts beside the suckers
    for sd in (-1, 1):
        nm = q(460); K, S_ = (x.ravel() for x in np.meshgrid(np.linspace(0, 1, 5), np.linspace(.02 if a.decoy else .775 if a.tent else .12, min(cut, .97)-.015, nm))); th = np.full(len(S_), sd*.92); r = a.rad(S_); p = a.surf(S_, th, -.01*r); n = a.normal(S_, th*.72); sc = 1+.24*np.sin(S_*a.L/np.maximum(r.mean(), .05)*3.1+sd)+.14*n_sml(p)
        V = p+n*(r*.23*K*sc*smooth(0, .12, S_-S_.min())*smooth(0, .05, S_.max()-S_))[:, None]+a.at(a.S, S_)*(sd*r*.13*K**2)[:, None]; F, uv = grid(5, nm); M[pre+'web'].add(V, F, uv, mix(np.array([.085, .020, .021]), np.array([.24, .088, .080]), K[:, None]), *a.wts(S_))
    # suckers and hooks
    s, k, sk, hk = (.085 if not a.decoy else .025), 0, [], []; lo, hi = (.05, .48) if a.decoy else (.80, .925) if a.tent else (.27, .66); s = .775 if a.tent else s
    while s < min(cut, .985)-.012:
        r = float(a.rad(s)); sd = 1 if k % 2 else -1; j = rng.normal(0, .05)
        if lo < s < hi: hk.append((s, sd*(.34+j), r*rng.uniform(.85, 1.15))); (rng.uniform() < .8) and sk.append((s+.25*r/a.L, sd*(.72+j), r*.10*rng.uniform(.7, 1.2))); s += r*.56*rng.uniform(.85, 1.15)/a.L
        else: (rng.uniform() > .03) and sk.append((s, sd*(.40+j), (r*.235+.003)*rng.uniform(.80, 1.14))); s += max(r*.33, .016)*rng.uniform(.88, 1.12)/a.L
        k += 1
    sk, hk = np.array(sk), np.array(hk); fl, pk, pl, rg, dk = (.20, .075, .070), (.33, .155, .142), (.43, .255, .235), (.40, .25, .125), (.03, .010, .011)
    inst(M[pre+'sucker'], a, sk, [(.50, -.35), (.36, .10), (.52, .30), (.86, .55), (1., .85), (.95, 1.12), (.78, 1.28), (.60, 1.30), (.52, 1.24), (.44, 1.0), (.2, .92), (.01, .90)], [fl, fl, pk, pk, pl, pl, pl, rg, rg, dk, dk, dk], max(12, 2*q(11)), sk[:, 2], .20, .06, teeth=((7, .30, .05), (8, .20, .05)))
    if len(hk): hooks(a, hk, M[pre+'hook'], M[pre+'sucker'])
    if a.tent: return
    # photophores: small lenses set into the skin; most are dim, a few are lit
    L = []
    for t0, s0 in ((1.72, 0), (-1.72, .01), (2.55, .006), (-2.55, .016)):
        s = .09+s0 if not a.decoy else .03+s0
        while s < min(cut, .985)-.015: r = float(a.rad(s)); L.append((s, t0+rng.normal(0, .13), (r*.021+.0075)*rng.uniform(.65, 1.35))); s += max(r*1.05, .10)*rng.uniform(.6, 1.5)*(1 if a.decoy else 2.3)/a.L
    if cut >= 1: L += [(.986-.006*i, np.pi+rng.normal(0, .6), .021*(1-.07*i)) for i in range(7)]                # terminal light organ
    L = np.array(L); n = len(L); lum = np.clip(rng.lognormal(-1.75, 1.05, n), .02, 1.)*(.55 if not a.decoy else 1.7); lum[L[:, 0] > .95] = np.maximum(lum[L[:, 0] > .95], .7 if a.decoy else .28); lum = lum.clip(0, 1); PC[0] += n
    P, N, T, B = frames(a, L); prof = np.array([(1.9, -.55), (1.45, .22), (1.06, .52), (.98, .80), (.60, 1.08), (.01, 1.18)]); seg = q(12); m = len(prof); an = np.arange(seg)/seg*2*np.pi; R, H, A = np.repeat(prof[:, 0], seg), np.repeat(prof[:, 1], seg), np.tile(an, m)
    V = P[:, None]+L[:, 2][:, None, None]*((R*np.cos(A))[None, :, None]*T[:, None]*1.15+(R*np.sin(A))[None, :, None]*B[:, None]+H[None, :, None]*N[:, None]); F, uv = grid(seg, m, True); a0 = V[0][F]
    if (np.cross(a0[:, 2]-a0[:, 0], a0[:, 3]-a0[:, 1])*(a0.mean(1)-P[0])).sum() < 0: F, uv = F[:, ::-1], uv[:, ::-1]
    em = np.repeat(np.array([0, 0, .25, 1, 1, 1.]), seg)[None]*lum[:, None]; b, w = a.wts(L[:, 0]); F = (F[None]+(np.arange(n)*seg*m)[:, None, None]).reshape(-1, 4); M[pre+'photophore'].add(V.reshape(-1, 3), F, np.stack([em.ravel(), 0*em.ravel()], 1)[F]*.98+.01, np.ones(3), np.repeat(b, seg*m, 0), np.repeat(w, seg*m, 0))
PC = [0]
def hooks(a, L, mesh, flesh):
    P, N, T, B = frames(a, L); n = len(L); sz = L[:, 2]*(.92 if a.tent else .76)+.014; nt, sg = q(22), q(14); t = np.linspace(0, 1, nt); an = np.arange(sg)/sg*2*np.pi; ang = .15+t**1.2*1.75
    dx = np.concatenate([[0], np.cumsum(np.sin((ang[1:]+ang[:-1])/2))])/(nt-1); dz = np.concatenate([[0], np.cumsum(np.cos((ang[1:]+ang[:-1])/2))])/(nt-1); rt = np.repeat(.155*(1-t)**.85+.002, sg); A = np.tile(an, nt); a_ = np.repeat(ang, sg)
    lx, lz, ly = np.repeat(dx, sg)+rt*np.cos(A)*np.cos(a_), np.repeat(dz, sg)-rt*np.cos(A)*np.sin(a_), rt*np.sin(A)*.62; yaw = (rng.uniform(-1.9, 1.9, n) if a.tent else rng.normal(0, .25, n))[:, None]; T2 = T*np.cos(yaw)+B*np.sin(yaw); B2 = np.cross(N, T2); k = (sz*rng.uniform(.85, 1.15, n)*1.25)[:, None, None]
    V = P[:, None]+k*(-lx[None, :, None]*T2[:, None]+ly[None, :, None]*B2[:, None]+(lz+.22)[None, :, None]*N[:, None]); F, uv = grid(sg, nt, True); a0 = V[0][F]; c0 = np.repeat(V[0].reshape(nt, sg, 3).mean(1), sg, 0)
    F, uv = outward(V[0], F, uv, c0); F = (F[None]+(np.arange(n)*sg*nt)[:, None, None]).reshape(-1, 4); c = mix(np.array([.30, .13, .045]), np.array([.022, .009, .006]), smooth(.05, .65, np.repeat(t, sg))[:, None]); b, w = a.wts(L[:, 0])
    mesh.add(V.reshape(-1, 3), F, np.tile(uv, (n, 1, 1)), np.tile(c, (n, 1)), np.repeat(b, sg*nt, 0), np.repeat(w, sg*nt, 0)); f1, f2 = (.24, .095, .088), (.38, .195, .178)
    inst(flesh, a, L, [(.62, -.3), (.50, .08), (.46, .26), (.44, .42), (.36, .55), (.24, .58), (.16, .50)], [f1, f1, f2, f2, f2, f1, (.14, .04, .04)], q(16), sz*1.08, .12, .10)
for i, a in enumerate(ARMS): build(a, i)
build(DECOY, 0)

# ================= painted skin textures =================
N2 = TX; fy = sf.fftfreq(N2)[:, None].astype(np.float32)*N2; fx = sf.rfftfreq(N2)[None].astype(np.float32)*N2
def noise(lo, hi, ay=1., ax=1., p=0., seed=0):
    f = np.hypot(fx*ax, fy*ay)+1e-6; s = np.exp(-(np.log(f/np.sqrt(lo*hi))/np.log(hi/lo))**2*2)*(f**-p if p else 1.); w = np.random.default_rng(seed).normal(size=(N2, N2)).astype(np.float32); x = sf.irfft2(sf.rfft2(w, workers=2)*s, s=(N2, N2), workers=2).astype(np.float32); return x/x.std()
def dots(cells, rad, seed):
    """chromatophores: irregular pigment sacs of varied size"""
    r = np.random.default_rng(seed); g = (np.stack(np.meshgrid(np.arange(cells), np.arange(cells)), -1).reshape(-1, 2)+r.uniform(0, 1, (cells*cells, 2)))/cells; m = N2//2; u = (np.stack(np.meshgrid(np.arange(m), np.arange(m)), -1).reshape(-1, 2)+.5)/m; d, i = cKDTree(g % 1, boxsize=1).query(u.astype(np.float32), workers=2); R = (rad*r.lognormal(0, .45, len(g)))[i]/cells; x = np.clip((R-d)/(R*.55)+.5, 0, 1).reshape(m, m).astype(np.float32); return np.asarray(Image.fromarray(x).resize((N2, N2), Image.BICUBIC))
def cushions(nu, nv, seed):
    """Pholidoteuthis-type dermal cushions: low, soft, irregular, lapping toward the arms. returns height, groove"""
    r = np.random.default_rng(seed); m = N2//2; j, i = np.meshgrid(np.arange(nv), np.arange(nu), indexing='ij'); g = np.stack([((i+.5*(j % 2)+r.normal(0, .17, i.shape))/nu).ravel() % 1, ((j+.5+r.normal(0, .17, i.shape))/nv).ravel() % 1], 1)
    asp = nv/nu; g2 = g*[1, 1/asp*1.0]; u = (np.stack(np.meshgrid(np.arange(m), np.arange(m)), -1).reshape(-1, 2)+.5)/m; d, k = cKDTree(g2 % [1, 1/asp], boxsize=[1, 1/asp]).query((u*[1, 1/asp]).astype(np.float32), k=2, workers=2); e = ((d[:, 1]-d[:, 0])*nu).reshape(m, m); off = (((u[:, 1]-g[k[:, 0], 1]+.5) % 1-.5)*nv).reshape(m, m); t = r.normal(0, 1, len(g))[k[:, 0]].reshape(m, m)
    up_ = lambda x: np.asarray(Image.fromarray(x.astype(np.float32)).resize((N2, N2), Image.BICUBIC)); return up_(1.15*np.sqrt(np.clip(1-(1-np.clip(e/.95, 0, 1))**2, 0, 1))-.34*off*smooth(0, .5, e)+.12*t), up_(smooth(.20, 0, e)), up_(t)
with ThreadPoolExecutor(2) as ex:
    J = [ex.submit(noise, 3, 12, 1, 1, .6, 1), ex.submit(noise, 14, 60, 1, 1, .4, 2), ex.submit(noise, 90, 340, 1, 1, .2, 3), ex.submit(noise, 20, 90, .25, 1.6, 0, 4), ex.submit(noise, 400, 1300, 1, 1, 0, 5), ex.submit(dots, 230, .30, 6), ex.submit(dots, 110, .24, 7), ex.submit(cushions, 84, 76, 8), ex.submit(cushions, 24*NA, 140, 9)]; nA, nB, nC, wrk, grit, d1, d2, CU, CA = [x.result() for x in J]
up2 = lambda a, W, H: np.stack([np.asarray(Image.fromarray(a[..., c].astype(np.float32)).resize((W, H), Image.BICUBIC)) for c in range(3)], -1) if a.ndim == 3 else np.asarray(Image.fromarray(a.astype(np.float32)).resize((W, H), Image.BICUBIC))
cscale = 1.
def finish(name, mac, cush=None, cmask=0., size=(8., 8.), abr=1.0, wr=1., H=None, W=None):
    """mac: macro colour (h,w,3). cush: (height, groove, tint). size: metres (u,v) covered"""
    H = H or N2; W = W or N2; R = lambda a: np.roll(a, sum(map(ord, name))*3 % N2, 1)[:H, :W]; c = np.clip(up2(mac, W, H), .002, 1); lum = c.mean(-1, keepdims=True); pale = smooth(.06, .30, lum)
    a_, b_, c_, w_, g_, e1, e2 = map(R, (nA, nB, nC, wrk, grit, d1, d2)); ridg = 1-np.minimum(np.abs(w_), 1.6)
    c = c*(1+.20*a_+.16*b_+.09*c_+.05*g_)[..., None].clip(.35, 1.9); c = c*(1-(.50*e1*(.45+.55*pale[..., 0]))[..., None]*np.array([.62, 1., .92])); c = c*(1-(.42*e2)[..., None]*np.array([.55, 1, .95])*(.3+.7*pale)); h = .0016*ridg*wr+.0011*b_+.0005*c_+.00022*g_+.0006*e1
    if cush is not None: ch, cg, ct = (x[:H, :W] for x in cush); cm = np.broadcast_to(cmask, ch.shape); h = h+.0088*ch*cm*cscale; c = c*(1-(.20*cg*cm)[..., None])*(1+(.13*ct*cm)[..., None]).clip(.5, 1.6)*(1+(.22*(ch-.6)*cm)[..., None]).clip(.6, 1.5)
    ab = smooth(2.35, 2.85, .70*b_+.75*a_+.50*c_)*abr; c = mix(c, np.array([.27, .150, .140])*(1+.12*c_)[..., None], (ab*.62)[..., None]); h = h-.0016*ab                       # rubbed epidermis
    r = np.random.default_rng(len(name)*7); im = Image.new('L', (W, H)); from PIL import ImageDraw; dr = ImageDraw.Draw(im)
    for _ in range(int(26*abr)):                                                                            # old scars: rakes and sucker rings
        x, y, t, l = r.uniform(0, W), r.uniform(0, H), r.uniform(0, 6.28), r.uniform(.02, .11)*H; p = [(x+l*k*np.cos(t+.5*k*r.uniform(-1, 1))*W/size[0]/(H/size[1]), y+l*k*np.sin(t)) for k in np.linspace(0, 1, 9)]; dr.line(p, fill=int(r.uniform(60, 190)), width=max(1, int(r.uniform(1, 3.5)*N2/4096)))
    for _ in range(int(16*abr)): x, y, rr = r.uniform(0, W), r.uniform(0, H), r.uniform(.02, .055); dr.ellipse([x-rr*W/size[0], y-rr*H/size[1], x+rr*W/size[0], y+rr*H/size[1]], outline=int(r.uniform(50, 130)), width=max(1, int(3*N2/4096)))
    sc = gaussian_filter(np.asarray(im, np.float32)/255, 1.1*N2/4096); c = mix(c, np.array([.30, .18, .17]), (sc*.45)[..., None]); h = h+.0012*sc
    c = c+(smooth(.9, 2.6, a_+.5*b_)*.020)[..., None]*np.array([.55, .80, 1.])                             # faint iridophore sheen
    if name == 'decoy': gl = (.16+.55*smooth(-.2, 1.8, a_+.45*b_)+.9*e2*smooth(0, 1.2, b_))*(.45+.55*smooth(.1, .7, np.linspace(0, 1, H))[:, None]); Image.fromarray((np.clip(gl[..., None]*np.array([.16, .62, .80]), 0, 1)[::-1]*255).astype(np.uint8)).save(f'{OUT}/decoy_glow.jpg', quality=93)
    px, py = size[0]/W, size[1]/H; gx = (np.roll(h, -1, 1)-np.roll(h, 1, 1))/(2*px); gy = (np.roll(h, -1, 0)-np.roll(h, 1, 0))/(2*py); n = np.stack([-gx, -gy, np.ones_like(gx)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True); rough = np.clip(.56+.05*b_+.05*c_-.08*pale[..., 0], .35, .85)
    c = np.clip(c, 0, 1); srgb = np.where(c < .0031308, c*12.92, 1.055*c**(1/2.4)-.055); sv = lambda n_, x: Image.fromarray((np.clip(x, 0, 1)[::-1]*255+.5).astype(np.uint8)).save(f'{OUT}/{n_}.jpg', quality=94, subsampling=0); sv(name+'_albedo', srgb); sv(name+'_normal', n*.5+.5); sv(name+'_rough', np.stack([1+0*rough, rough, 0*rough], -1))
def uvgrid(nu, nv): return np.meshgrid((np.arange(nu)+.5)/nu, (np.arange(nv)+.5)/nv)
jobs = []
U, Vv = uvgrid(360, 360); x = mix(X0, X1, Vv); phi = U*2*np.pi; P = mantle_pt(x.ravel(), phi.ravel()); m = pigment(P, np.cos(phi).ravel()).reshape(360, 360, 3); m *= (1+8*slack(x, phi)).clip(.50, 1.3)[..., None]; m *= mix(.62, 1, smooth(0, .03, Vv))[..., None]; jobs.append(('mantle', m, CU, 1., (9.0, 8.0)))
m = np.zeros((512, 512, 3))
for i, sgn in enumerate((-1, 1)):
    for j, side in enumerate((1, -1)):
        U, Vv = uvgrid(256, 256); A, B = U.ravel(), Vv.ravel(); P = fin_surface(A, B, sgn); c = pigment(P, np.full(len(P), .42 if side > 0 else -.34)).reshape(256, 256, 3); c = c*(1+.10*np.sin(U*230)*smooth(0, .2, Vv))[..., None]; c = mix(c, c*1.5+np.array([.035, .006, .006]), smooth(.72, 1, Vv)[..., None]); m[j*256:(j+1)*256, i*256:(i+1)*256] = c
jobs.append(('fins', m, None, 0., (11.5, 5.2), .45))
m = np.zeros((400, 300, 3)); G_, hx_ = HEADGRID; U, Vv = uvgrid(300, 296); ii = np.stack([(Vv*(nx-1)).ravel(), (U*nh).ravel()]); P = np.stack([map_coordinates(G_[..., c], ii, order=1, mode='wrap') for c in range(3)], 1); m[:296] = pigment(P, crown_up(P, nrm(P-np.stack([P[:, 0], 0*P[:, 0], 0*P[:, 0]], 1))[:, 2], np.ones(len(P)))).reshape(296, 300, 3)
for e_ in (-1, 1): po, t, *_ = polar(P, e_); m[:296] *= np.where(np.sign(P[:, 1]) == e_, mix(.22, 1, smooth(LID(t, e_)+np.radians(1), LID(t, e_)+np.radians(9), po)), 1).reshape(296, 300, 1)
U, Vv = uvgrid(150, 96); P = np.stack([mix(2.7, .8, Vv), -np.sin(U*2*np.pi)*.4, np.cos(U*2*np.pi)*.35-.95], -1).reshape(-1, 3); m[304:400, :150] = mix(pigment(P, np.cos(U*2*np.pi).ravel()*.35-.25).reshape(96, 150, 3), np.array([.26, .075, .065]), .40*smooth(.3, 1, Vv)[..., None]); m[296:304] = m[304:305]; m[304:400, 150:] = m[304:400, :150]; jobs.append(('head', m, None, 0., (6.2, 4.6)))
def arm_macro(a, n=64, l=512):
    U, Vv = uvgrid(n, l); S, TH = Vv.ravel(), U.ravel()*2*np.pi; N = a.normal(S, TH); g_ = a.G; P = np.stack([map_coordinates(g_[..., c], np.stack([S*(g_.shape[0]-1), TH/(2*np.pi)*g_.shape[1]]), order=1, mode='grid-wrap') for c in range(3)], 1); up = np.clip(N[:, 2]*.62+.34, -.55, 1); up = up if a.decoy else crown_up(P, up, smooth(.30, .10, S)); c = pigment(P, up); o = pale_oral(TH+.10*n_sml(P)); o = o*(1 if a.decoy else smooth(.75, .80, S) if a.tent else smooth(.05, .12, S)); c = mix(c, np.array([.27, .140, .130])*(1+.10*n_sml(P)+.12*n_mid(P))[:, None], (o*.92)[:, None])
    for e, on in ((0., a.decoy), (a.cut, a.cut < 1)): c = mix(c, np.array([.36, .12, .11]), (smooth(.03, .0, np.abs(S-e))*.8*on)[:, None])
    return c.reshape(l, n, 3)
m = np.concatenate([arm_macro(a) for a in ARMS], 1); v = uvgrid(N2, N2)[1]; th = (uvgrid(N2, N2)[0]*NA % 1)*2*np.pi; jobs.append(('arms', m, CA, smooth(.52, .26, v)*smooth(.07, .13, v)*.95*smooth(.95, 1.25, np.abs(wrap(th)))*(uvgrid(N2, N2)[0] < 8/NA), (2.05*NA, 11.), .55, .35))
m = arm_macro(DECOY, 128, 512); jobs.append(('decoy', m, None, 0., (2.1, 6.6), 1., 1., N2//2, N2//4))
with ThreadPoolExecutor(2) as ex: list(ex.map(lambda j: finish(*j), jobs))
# tileable flesh micro-normal for small parts + lid
h = .5*(1-np.abs(wrk[:1024, :1024]))+.35*nC[:1024, :1024]; h = np.asarray(h); gx, gy = np.gradient(h, axis=1)*.5, np.gradient(h, axis=0)*.5; n = np.stack([-gx, -gy, 1+0*gx], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True); Image.fromarray(((n[::-1]*.5+.5)*255).astype(np.uint8)).save(f'{OUT}/flesh_normal.jpg', quality=93, subsampling=0)
# iris
m = 1024; yy, xx = np.meshgrid(np.linspace(-1, 1, m), np.linspace(-1, 1, m), indexing='ij'); R = np.hypot(xx, yy)*80; A = np.arctan2(yy, xx); w = nB[:m, :m]*1.; fb = sum(np.sin(A*f+p+R*.06*g+w*.5) for f, p, g in zip((29, 53, 88, 131, 197), rng.uniform(0, 6, 5), (1, -2, 1.5, -1, 2)))/3.2
pup = 38.5+1.0*np.sin(A*2+.4)+.25*w; c = np.array([.085, .066, .066])*(.70+.05*fb+.34*w)[..., None].clip(.1, 2); c = mix(c, np.array([.15, .18, .21]), (np.exp(-((R-pup-1.4)/1.2)**2)*.45*(.7+.3*w).clip(0, 1.4))[..., None]); c = mix(c, np.array([.055, .014, .016]), smooth(44, 54, R)[..., None]); c = c*smooth(pup-.8, pup+.9, R)[..., None]+np.array([.0016, .0026, .0045])*np.exp(-(R/30)**2)[..., None]
c = np.clip(c, 0, 1); Image.fromarray((np.where(c < .0031308, c*12.92, 1.055*c**(1/2.4)-.055)[::-1]*255).astype(np.uint8)).save(f'{OUT}/eye_albedo.jpg', quality=95, subsampling=0)
ramp = np.linspace(0, 1, 256)**1.6; Image.fromarray((np.tile((ramp[:, None]*np.array([.30, .80, 1.]))[None], (8, 1, 1))*255).astype(np.uint8)).save(f'{OUT}/glow_ramp.png')

# ================= exact length, export =================
att = np.concatenate([v for k in M if not k.startswith('decoy') for v in (M[k].d['V'] if k != 'lips' else [])]); lo, hi = att[:, 0].min(), att[:, 0].max(); K = TOTAL/(hi-lo); cx = (hi+lo)/2; fix = lambda V: (V-np.array([cx, 0, 0]))*K; out = {}
for k, me in M.items():
    for f_, v_ in me.d.items(): x = np.concatenate(v_); out[f'{k}/{f_}'] = (fix(x) if f_ == 'V' else x).astype(np.int32 if f_ in 'FB' else np.float32)
out.update(bone_names=np.array([b[0] for b in BONES]), bone_head=fix(np.array([b[1] for b in BONES])), bone_tail=fix(np.array([b[2] for b in BONES])), bone_parent=np.array([b[3] for b in BONES]), eye_near=fix(EC[-1]), decoy_mid=fix(DECOY.C[170]), decoy_cut=fix(DECOY.C[0]), stump=fix(ARMS[5].C[int(.34*400)]), beak=fix(np.array([-.85, BY, BZ])), hooks_at=fix(ARMS[7].C[190]), club=fix(ARMS[8].C[348]), club_far=fix(ARMS[9].C[348]))
np.savez(f'{OUT}/geo.npz', **out); T_ = {k: 2*len(out[f'{k}/F']) for k in M}; print(T_, 'total', sum(T_.values())); print('bones', len(BONES), 'photophores', PC[0], 'K', round(K, 4), 'arms m', [round(float(a.L*K*a.cut), 1) for a in ARMS])
