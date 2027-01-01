"""Bermuda: silhouette stand-in only (brief gives no species or size). usage: bermuda.py out.npz [length]"""
import numpy as np, sys
from scipy.interpolate import PchipInterpolator as PI
L = float(sys.argv[2]) if len(sys.argv) > 2 else 38.; rng = np.random.default_rng(3); V, F, n = [], [], 0
def add(v, f):
    global n
    V.append(v); F.append(f+n); n += len(v)
def grid(nu, nv):
    i, j = (x.ravel() for x in np.meshgrid(np.arange(nu), np.arange(nv-1))); k = (i+1) % nu; return np.stack([j*nu+i, j*nu+k, (j+1)*nu+k, (j+1)*nu+i], 1)
def loft(x, ry, top, bot, zoff=0, seg=72, lump=.0):
    a = np.arange(seg)/seg*2*np.pi; zc, rz = (top+bot)/2, (top-bot)/2; c, s = np.cos(a), np.sin(a); e = 1+lump*(np.sin(3*a[None]+x[:, None]*40)+.6*np.sin(5*a[None]-x[:, None]*77))
    add(np.stack([np.repeat(x, seg), (np.outer(ry, s)*e).ravel(), (np.outer(rz, c)*e+(zc+zoff)[:, None]).ravel()], 1)*L, grid(seg, len(x)))
t = np.linspace(0, 1, 260)**1.15; q = lambda *p: PI(*zip(*p))(t)
loft(-t, q((0, .0006), (.006, .0045), (.04, .009), (.12, .016), (.19, .027), (.26, .055), (.42, .088), (.55, .082), (.72, .044), (.88, .014), (1, .004)),
     q((0, .0030), (.006, .0075), (.04, .0105), (.12, .0175), (.19, .032), (.235, .055), (.31, .079), (.42, .098), (.55, .091), (.72, .056), (.88, .022), (1, .009)),
     q((0, .0016), (.006, -.002), (.04, -.0032), (.12, -.004), (.19, -.008), (.235, -.050), (.31, -.078), (.42, -.092), (.55, -.082), (.72, -.046), (.88, -.018), (1, -.007)), lump=.012)
t = np.linspace(0, 1, 110); jx = -(.006+.255*t); drop = -(.040*(1-t)**1.25+.014+.004*np.sin(t*9)); tp = q((0, .0006), (.03, .004), (.3, .006), (1, .026)); loft(jx, q((0, .0006), (.03, .004), (.3, .010), (1, .044)), drop+tp*.8, drop-tp*1.1, lump=.02)
for s in (-1, 1):
    for i in range(31):
        for up in (0, 1):
            f = .010+i*.0058+rng.normal(0, .0007); h = (.0075+.0055*abs(np.sin(i*1.3+up)))*rng.uniform(.7, 1.15)*(1-.35*i/31); k = np.linspace(0, 1, 9); a = np.arange(10)/10*2*np.pi; r = .0019*(1-k)**.8+.0001
            y = s*np.interp(f, [.006, .04, .12, .19], [.0035, .0075, .0135, .023]) if not up else s*np.interp(f, [.01, .08, .19], [.0035, .0085, .025]); z = -.002 if not up else np.interp(f, -jx, drop)+np.interp((f-.006)/.255, t, tp)*.55; d = 1 if up else -1; lean = rng.normal(0, .15)
            v = np.stack([-f+np.outer(r, np.cos(a))-(h*(.35*k**2+lean*k))[:, None], y+np.outer(r, np.sin(a))+s*(h*.12*np.sin(k*3))[:, None], z+np.outer(d*h*k, np.ones(10))], -1).reshape(-1, 3)*L; add(v, grid(10, 9))
def blade(p0, d, chord, thick, vert=False):
    t = np.linspace(0, 1, 50); seg = 40; a = np.arange(seg)/seg*2*np.pi; c = np.array(p0)+np.stack([d[0]*t**1.3, d[1]*t, d[2]*t], 1); ch = chord*np.sqrt(np.clip(1-t**2.3, 0, 1))*(.70+.45*np.sin(np.clip(t*1.7, 0, 1)*np.pi))+.0004; A, B = np.outer(ch, np.cos(a)), np.outer(ch*thick, np.sin(a)); o = np.stack([A, B, 0*A], -1) if vert else np.stack([A, 0*A, B], -1); add((c[:, None]+o).reshape(-1, 3)*L, grid(seg, 50))
for s in (-1, 1): blade((-.33, s*.05, -.05), (-.12, s*.12, -.09), .030, .16); blade((-.66, s*.03, -.03), (-.08, s*.075, -.055), .021, .16)
for s, h in ((1, .098), (-1, .080)): blade((-.972, 0, 0), (-.075, 0, s*h), .024, .16, True)
np.savez(sys.argv[1], V=np.concatenate(V).astype(np.float32), F=np.concatenate(F).astype(np.int32))
