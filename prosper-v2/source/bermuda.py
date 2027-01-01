"""Bermuda (Brontorhina bathyalis), 14 m: backdrop model built from the dossier's trait list.
Great-white / whale-shark bulk, Atlanticopristis rostrum, beak-like tooth plates, Edaphon pectorals, spines on fins,
flanks and tail.  Snout tip at x=0, body along -x, +Z up.   usage: bermuda.py out.npz [length=14]"""
import numpy as np, sys
from scipy.interpolate import PchipInterpolator as PI
L = float(sys.argv[2]) if len(sys.argv) > 2 else 14.; rng = np.random.default_rng(3); V, F, C, n = [], [], [], 0
RED, DARK, PALE, HORN, FLESH = (np.array(c) for c in ([.060, .016, .015], [.018, .009, .010], [.17, .115, .105], [.34, .27, .19], [.12, .030, .030]))
def add(v, f, c):
    global n
    V.append(v); F.append(f+n); C.append(np.broadcast_to(c, (len(v), 3)).copy()); n += len(v)
def grid(nu, nv): i, j = (x.ravel() for x in np.meshgrid(np.arange(nu), np.arange(nv-1))); k = (i+1) % nu; return np.stack([j*nu+i, j*nu+k, (j+1)*nu+k, (j+1)*nu+i], 1)
def sm(a, b, x): t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)
def prof(t, *p): return PI(*zip(*p))(t)
# ---- body profile (fractions of length, s = distance behind the snout tip)
RY = lambda s: prof(s, (.150, .004), (.165, .026), (.20, .046), (.25, .063), (.31, .078), (.40, .091), (.50, .088), (.62, .067), (.74, .040), (.84, .021), (.90, .0155), (.95, .012), (1., .004))
TOP = lambda s: prof(s, (.150, .004), (.165, .022), (.20, .041), (.25, .060), (.31, .077), (.40, .093), (.50, .088), (.62, .065), (.74, .040), (.84, .021), (.90, .015), (.95, .012), (1., .004))
BOT = lambda s: prof(s, (.150, -.004), (.165, -.012), (.20, -.019), (.245, -.030), (.285, -.066), (.33, -.082), (.42, -.095), (.50, -.088), (.62, -.064), (.74, -.038), (.84, -.019), (.90, -.014), (.95, -.011), (1., -.004))
def skin(s, a):
    """a: 0 = back, pi = belly. broad body ridges and slack folds of whale-shark hide, gill slits"""
    y, c = np.sin(a), np.cos(a); sq = (np.abs(y)**2.3+np.abs(c)**2.3)**(-1/2.3); ry, tp, bt = RY(s), TOP(s), BOT(s); zc = (tp+bt)/2; r = 1+.016*np.exp(-((np.abs(np.angle(np.exp(1j*a)))-1.05)/.07)**2)*sm(.26, .36, s)*sm(.9, .7, s)+.013*np.exp(-((np.abs(np.angle(np.exp(1j*a)))-1.5)/.07)**2)*sm(.30, .40, s)*sm(.92, .75, s)
    r = r+.0022*np.sin(160*s+9*np.sin(3*a+20*s))*np.sin(17*a+60*s)+.0016*np.sin(37*a+210*s)+.007*np.sin(5*a+40*s)*np.sin(31*s+2*a)+.004*np.sin(11*a-70*s); side = np.exp(-((np.abs(np.angle(np.exp(1j*a)))-1.62)/.50)**4)
    gill = sum(np.exp(-((s-(.262+.0125*i)-.006*np.cos(a))/.0021)**2) for i in range(5))*side; lip = sum(np.exp(-((s-(.2575+.0125*i)-.006*np.cos(a))/.0030)**2) for i in range(5))*side
    return np.stack([-s, ry*y*sq*(r-.085*gill+.030*lip), zc+(tp-bt)/2*c*sq*(r-.02*gill)], -1), gill
seg, ns = 260, 520; s = np.concatenate([np.linspace(.150, .345, 260), np.linspace(.346, 1, ns-260)]); S, A = (x.ravel() for x in np.meshgrid(s, np.arange(seg)/seg*2*np.pi, indexing='ij')); P, g = skin(S, A); up = np.cos(A)+.16*np.sin(9*S*6+3*A)+.10*np.sin(50*S-5*A)
col = DARK+(RED-DARK)*sm(.95, .1, up)[:, None]; col = col+(PALE-col)*sm(-.25, -.75, up)[:, None]; col = col*(1-.85*np.clip(g, 0, 1))[:, None]; col *= np.where((S < .26) & (np.cos(A) < -.55), .55, 1)[:, None]; mot = np.sin(61*S+5*A)*np.sin(13*A-90*S)+.7*np.sin(150*S-23*A)*np.sin(31*A+70*S); col = col*(1+.20*mot)[:, None]; col = col+(PALE*.6-col)*(.45*sm(1.05, 1.5, mot)*sm(-.4, .3, np.cos(A)))[:, None]; add(P*L, grid(seg, ns), col)
# ---- rostrum: long flat cartilage blade, lateral barbs hooked backward and serrated behind
t = np.linspace(0, 1, 90); rs = .006+.170*t; w = prof(t, (0, .0045), (.05, .0090), (.5, .0122), (.85, .0175), (1, .0270)); h = prof(t, (0, .0020), (.1, .0032), (.6, .0052), (.88, .0100), (1, .0170)); zr = prof(t, (0, .0005), (.8, .001), (1, .004)); a = np.arange(48)/48*2*np.pi; q = (np.abs(np.sin(a))**3+np.abs(np.cos(a))**3)**(-1/3)
v = np.stack([np.repeat(-rs, 48), np.outer(w, np.sin(a)*q).ravel(), (np.outer(h, np.cos(a)*q)+zr[:, None]).ravel()], 1); add(v*L, grid(48, 90), (RED*.9+(PALE-RED)*.45*sm(.2, -.8, np.cos(np.tile(a, 90)))[:, None])); add(np.stack([-rs[0]+.0035*np.cos(np.repeat(np.linspace(0, np.pi/2, 8), 48)), np.outer(w[0]*np.sin(np.linspace(0, np.pi/2, 8)), np.sin(a)*q).ravel(), np.outer(h[0]*np.sin(np.linspace(0, np.pi/2, 8)), np.cos(a)*q).ravel()+zr[0]], 1)*L, grid(48, 8), RED)
def spike(p, d, back, ln, r, col=HORN, m=16, sg=12, serr=0., flat=1.):
    """tapering curved spine from p along d, swept toward -x"""
    d = np.array(d, float); d /= np.linalg.norm(d); k = np.linspace(0, 1, m); c = np.array(p)+np.outer(k*ln, d)+np.outer(back*ln*k**1.9, [-1, 0, 0]); T = np.gradient(c, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); X = np.array([1., 0, 0]); A_ = X-T*(T@X)[:, None]; A_ /= np.linalg.norm(A_, axis=1, keepdims=True)+1e-9; B_ = np.cross(T, A_); an = np.arange(sg)/sg*2*np.pi; rr = r*(1-k)**.75+r*.03
    e = 1+serr*(np.arange(m) % 2)[:, None]*np.clip(-np.cos(an), 0, 1)[None]**3; o = (rr[:, None]*np.cos(an)*e)[..., None]*A_[:, None]+(rr[:, None]*np.sin(an)*flat)[..., None]*B_[:, None]; cc = col*(.45+.75*k)[:, None]; add((c[:, None]+o).reshape(-1, 3)*L, grid(sg, m), np.repeat(cc, sg, 0))
for sd in (-1, 1):
    for i in range(21):
        f = .010+i*.0074; ln = .0185*(.72+.5*np.sin(np.pi*min(1, (i+3)/21)))*rng.uniform(.88, 1.1); spike((-f, sd*np.interp(f, rs, w)*.86, np.interp(f, rs, zr)), (-.28, sd, rng.normal(0, .05)),   .42, ln, .0031, serr=.55, flat=.55)
# ---- jaws: lower jaw hangs a little open; fused tooth plates make a parrot-like beak with serrated rims
t = np.linspace(0, 1, 70); js = .183+.110*t; drop = -.026*(1-t)**1.2; a = np.arange(56)/56*2*np.pi; jw = prof(t, (0, .004), (.10, .020), (.45, .041), (1, .064)); jt = prof(t, (0, -.022), (.5, -.030), (1, -.030)); jb = prof(t, (0, -.029), (.15, -.039), (.5, -.056), (1, -.070))
v = np.stack([np.repeat(-js, 56), np.outer(jw, np.sin(a)).ravel(), ((jt+jb)/2+drop)[:, None].repeat(56, 1).ravel()+np.outer((jt-jb)/2, np.cos(a)).ravel()], 1); add(v*L, grid(56, 70), FLESH*.5+(PALE*.8-FLESH*.5)*sm(.3, -.5, np.cos(np.tile(a, 70)))[:, None])
def plate(sgn, x0, ln, wd, ht, z0, slope):
    """fused chimaera-type plate: thick horseshoe rim rising to a hooked point in front, serrated along the edge"""
    nk, nu_ = 30, 91; k, u = (x.ravel() for x in np.meshgrid(np.linspace(0, 1, nk), np.linspace(-1, 1, nu_), indexing='ij')); th = u*1.45; peak = np.exp(-(u/.20)**2); hh = ht*(.50+.62*peak+.10*np.cos(u*9)*(1-peak))*(1-.55*np.abs(u)**3)+.0011*(np.arange(len(u)) % 2)*k**4
    for off in (0, 1): w_ = .0065*(1-k**1.5)*off; x = -(x0+w_+ln*(1-np.cos(th)))+sgn*-.0+.006*peak*k**2*(-1 if sgn > 0 else .4); y = (wd-w_)*np.sin(th); z = z0+slope*(x+x0)+sgn*hh*k; f = np.array([[i*nu_+j, i*nu_+j+1, (i+1)*nu_+j+1, (i+1)*nu_+j] for i in range(nk-1) for j in range(nu_-1)]); add(np.stack([x, y, z], 1)*L, f, (FLESH*.6+(HORN*.62-FLESH*.6)*sm(.12, .5, k)[:, None])*(1-.45*sm(.75, 1, k))[:, None]*(1+.16*np.sin(u*60+k*3))[:, None])
plate(-1, .182, .060, .030, .0235, -.0135, .20); plate(1, .188, .060, .028, .0200, -.0515, -.16)
# ---- eyes: large, walleye / great-white
for sd in (-1, 1):
    u, w_ = (x.ravel() for x in np.meshgrid(np.arange(36)/36*2*np.pi, np.linspace(0, 1.45, 18))); c0 = np.array([-.213, sd*.0455, .016]); r = .0098; v = c0+r*np.stack([np.sin(w_)*np.cos(u), sd*np.cos(w_)*1.0, np.sin(w_)*np.sin(u)], 1); add(v*L, grid(36, 18), np.where((w_ < .62)[:, None], [.004, .004, .005], [.075, .060, .035])); w2 = np.linspace(0, 1, 8); uu, ww = (x.ravel() for x in np.meshgrid(np.arange(36)/36*2*np.pi, w2)); rr = r*(1.02+.42*ww); add(np.stack([c0[0]+rr*np.cos(uu), c0[1]+sd*(.0016-.010*ww**1.5+.0015*np.sin(np.pi*ww)), c0[2]+rr*np.sin(uu)], 1)*L, grid(36, 8), DARK*1.3)
# ---- fins: real planform, thick root, cambered, slightly ragged trailing edge
def fin(p0, span, root, tip, sweep, th, curl=0., axis=(0, 1, 0), lift=(0, 0, 1), col=(RED, DARK), notch=.0):
    m, sg = 60, 44; k = np.linspace(0, 1, m); an = np.arange(sg)/sg*2*np.pi; ax, lf = np.array(axis, float), np.array(lift, float); ch = (root+(tip-root)*k**.85)*np.sqrt(np.clip(1-k**7, 0, 1))+.0006; c = np.array(p0)+np.outer(k*span, ax)+np.outer(curl*span*k**2, lf)+np.outer(sweep*k**1.25+ch*.08, [-1, 0, 0])
    xa = np.cos(an)*.5-.5; thk = th*(1-.82*k)[:, None]*(np.sin(an)*(np.clip(-xa, 0, 1)**.35)*(1-.25*np.clip(-xa, 0, 1))); X = xa[None]*ch[:, None]*(1+notch*(.22*np.sin(k*131)+.30*np.sin(k*23+1))[:, None]*np.clip(-xa, 0, 1)**4); nr = np.cross(ax, [1, 0, 0]); add((c[:, None]+X[..., None]*np.array([1., 0, 0])+thk[..., None]*nr).reshape(-1, 3)*L, grid(sg, m), (col[0]*.9+(col[1]-col[0]*.9)*np.repeat(k, sg)[:, None])); return c, ch
nz = lambda v: np.array(v)/np.linalg.norm(v); CB = (RED, DARK)
for sd in (-1, 1):
    c, ch = fin((-.318, sd*.062, -.040), .245, .155, .034, .125, .021, -.14, nz((0, sd, -.34)), notch=.05)                                        # broad Edaphon-type pectorals
    for i in range(7): j = 6+i*8; spike(c[j]/1., (.35, sd*.25, .35), .9, .018*(1-.07*i), .0022)
    fin((-.655, sd*.034, -.050), .070, .060, .018, .040, .010, -.1, nz((0, sd, -.7)), notch=.04); spike((-.655, sd*.045, -.055), (0, sd*.5, -.6), .9, .020, .0020)
    for i in range(15): x = .36+i*.036; P, _ = skin(np.array([x]), np.array([sd*(1.28 if i % 2 else 1.72)])); spike(P[0]*[1, .985, 1], (.05, sd, .25 if i % 2 else -.15), .95, .0165*(1-.35*max(0, x-.6)/.3)*rng.uniform(.85, 1.15), .0024)
    for i in range(3): spike((-.885-.016*i, sd*.0135, .0), (0, sd, .1), 1.0, .011, .0026, flat=.4)                                                       # unicornfish-type tail barbs
fin((-.400, 0, .083), .118, .110, .026, .085, .013, axis=(0, 0, 1), lift=(0, 1, 0), notch=.05); spike((-.392, 0, .088), (-.15, 0, 1), .55, .090, .0044)
fin((-.700, 0, .043), .046, .052, .014, .036, .008, axis=(0, 0, 1), lift=(0, 1, 0), notch=.05); spike((-.694, 0, .045), (-.15, 0, 1), .55, .040, .0032); fin((-.745, 0, -.034), .034, .038, .011, .028, .007, axis=(0, 0, -1), lift=(0, 1, 0))
fin((-.915, 0, .002), .150, .068, .016, .070, .011, axis=nz((-.12, 0, 1)), lift=(0, 1, 0), notch=.04); fin((-.915, 0, -.002), .108, .062, .016, .046, .011, axis=nz((-.08, 0, -1)), lift=(0, 1, 0), notch=.04)
V = np.concatenate(V); V[:, 0] *= L/(V[:, 0].max()-V[:, 0].min()); V[:, 0] -= V[:, 0].max(); np.savez(sys.argv[1], V=V.astype(np.float32), F=np.concatenate(F).astype(np.int32), C=np.concatenate(C).astype(np.float32)); print('bermuda', len(V), 'verts, extent', np.round(np.ptp(V, 0), 2))
