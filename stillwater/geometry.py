"""Stillwater - pure geometry (numpy only, no Blender).

Everything on the dome comes from one rule: two families of spirals that cross at a
constant angle on an inverted-catenary dome. In the conformal coordinate u (du = ds/r)
those spirals are straight lines, so every cell is the same rhombus, merely scaled.
Units are metres, z is up, the lake surface is z = 0.
"""
import numpy as np

N = 28            # spirals in each direction = arches = columns = cloister bays
R_WATER = 21.65   # radius at the lake: the span of the Pantheon, 43.3 m
H_APEX = 40.0     # height of the (virtual) apex
R_OCULUS = 2.9    # radius of the opening to the sky
PULL = 7.0        # a weight hung at the middle of the chain: makes the dome pointed
Z_SPRING = 7.4    # height at which each column splits into two ribs
ROWS = 15         # half-rows of cells between springing and crown


# ------------------------------------------------------------------ mesh container
class Mesh:
    """Accumulates quads/tris with a material slot per face and one UV set."""

    def __init__(self):
        self.v, self.f, self.m, self.uv, self.n = [], [], [], [], 0

    def add(self, verts, faces, mat=0, uv=None):
        verts = np.asarray(verts, float).reshape(-1, 3)
        faces = np.asarray(faces, int)
        if faces.shape[1] == 3:
            faces = np.column_stack([faces, np.full(len(faces), -1 - self.n)])
        self.v.append(verts)
        self.f.append(faces + self.n)
        self.m.append(np.broadcast_to(np.asarray(mat, int), (len(faces),)).copy())
        self.uv.append(np.zeros((len(verts), 2)) if uv is None else np.asarray(uv, float).reshape(-1, 2))
        self.n += len(verts)
        return self

    def grid(self, P, mat=0, uv=None, close_u=False, close_v=False, flip=False):
        """P: (nu, nv, 3) lattice of points -> quads. mat may be per v-strip."""
        P = np.asarray(P, float)
        nu, nv = P.shape[:2]
        iu = np.arange(nu if close_u else nu - 1)
        iv = np.arange(nv if close_v else nv - 1)
        a, b = np.meshgrid(iu, iv, indexing="ij")
        a2, b2 = (a + 1) % nu, (b + 1) % nv
        q = np.stack([a * nv + b, a2 * nv + b, a2 * nv + b2, a * nv + b2], -1).reshape(-1, 4)
        if flip:
            q = q[:, ::-1]
        if np.ndim(mat) == 1:
            mat = np.broadcast_to(np.asarray(mat)[None, :], a.shape).reshape(-1)
        return self.add(P.reshape(-1, 3), q, mat, None if uv is None else uv.reshape(-1, 2))

    def merge(self, other, M=None):
        v, f, m, uv = other.arrays()
        if M is not None:
            v = v @ np.asarray(M)[:3, :3].T + np.asarray(M)[:3, 3]
        g = np.where(f < 0, -1 - self.n, f)
        self.v.append(v); self.f.append(g + self.n); self.m.append(m); self.uv.append(uv)
        self.n += len(v)
        return self

    def arrays(self):
        return np.vstack(self.v), np.vstack(self.f), np.concatenate(self.m), np.vstack(self.uv)


def rotz(a, t=(0, 0, 0)):
    c, s = np.cos(a), np.sin(a)
    M = np.eye(4); M[:2, :2] = [[c, -s], [s, c]]; M[:3, 3] = t
    return M


def smooth(x, a=0.0, b=1.0):
    x = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


# ------------------------------------------------------------------ the dome surface
class Dome:
    """Hang a chain with a weight at its middle, turn it upside down, spin it."""

    def __init__(self):
        curve = lambda r, a: a * (np.cosh((r + PULL) / a) - np.cosh(PULL / a))
        lo, hi = 3.0, 60.0
        for _ in range(90):                       # solve the chain parameter for our height
            a = (lo + hi) / 2
            lo, hi = (a, hi) if curve(R_WATER, a) > H_APEX else (lo, a)
        self.a = a
        r = np.linspace(R_WATER + 0.6, R_OCULUS * .55, 6000)
        z = H_APEX - curve(r, a)
        ds = np.hypot(np.diff(r), np.diff(z))
        u = np.concatenate([[0], np.cumsum(ds / (0.5 * (r[1:] + r[:-1])))])
        self.u, self.r, self.z = u, r, z
        self.dr, self.dz = np.gradient(r, u), np.gradient(z, u)
        self.u0 = np.interp(Z_SPRING, z, u)
        self.u1 = np.interp(-R_OCULUS, -r, u)
        self.D = (self.u1 - self.u0) / ROWS       # half height of a cell in u
        self.aspect = self.D / (np.pi / N)

    def at(self, th, u, d=0.0):
        """Point at angle th, height u, offset d*L along the outward normal."""
        r, z = np.interp(u, self.u, self.r), np.interp(u, self.u, self.z)
        dr, dz = np.interp(u, self.u, self.dr), np.interp(u, self.u, self.dz)
        k = np.hypot(dr, dz)
        nr, nz = dz / k, -dr / k
        L = r * np.pi / N
        rr, zz = r + d * L * nr, z + d * L * nz
        return np.stack([rr * np.cos(th), rr * np.sin(th), zz], -1)

    def scale(self, u):
        return np.interp(u, self.u, self.r) * np.pi / N


# Moulding of a rib, from crest to aperture and back along the inside.
# (blend, inset, depth): inset shrinks the rhombus, blend morphs it into the almond.
def moulding(fine=True):
    n = 5 if fine else 3
    arc = lambda b0, b1, d0, d1: [(b0 + (b1 - b0) * x, .150, d0 + (d1 - d0) * np.sin(x * np.pi / 2) ** .92)
                                  for x in np.linspace(0, 1, n + 1)[1:]]
    out = [(0, 0.0, .270), (0, .050, .266), (0, .092, .250), (0, .101, .232),
           (0, .106, .165), (0, .114, .152), (0, .142, .150), (0, .150, .140)]
    out += arc(0, .46, .140, .015) + [(.475, .15, .002), (.480, .15, -.030)]
    out += arc(.480, .87, -.030, -.125) + [(.885, .15, -.128), (.893, .15, -.112), (.980, .15, -.112), (1.0, .15, -.126)]
    rev = [(1.0, .15, -.145), (1.0, .15, -.34), (1.0, .15, -.36)]                          # gilded reveal
    inn = [(.98, .15, -.374), (.80, .15, -.372), (.79, .15, -.386), (.785, .15, -.440), (.77, .15, -.452),
           (.52, .15, -.450), (.51, .15, -.464), (.505, .15, -.518), (.49, .15, -.530),
           (.22, .15, -.530), (.21, .15, -.542), (.205, .15, -.592), (.19, .15, -.604),
           (0, .15, -.606), (0, .112, -.608), (0, .100, -.660), (0, .05, -.672), (0, 0.0, -.676)]
    if not fine:
        out = [o for k, o in enumerate(out) if k not in (1, 5, 6)]
        inn = [o for k, o in enumerate(inn) if k not in (2, 4, 6, 8, 10, 12, 16)]
    prof = np.array(out + rev + inn)
    m = np.zeros(len(prof) - 1, int)
    m[len(out) - 1:len(out) + 2] = 1              # slot 1 = gold leaf
    return prof, m


def openness(j):
    """Aperture half-width / half-height for cell row j: wide at the lake, narrowing
    to shuttered eyes at the shoulder, opening again towards the sky."""
    t = j / (ROWS - 1)
    w = .60 - .27 * smooth(t, .0, .75) + .16 * smooth(t, .80, 1.0)
    h = .74 - .10 * smooth(t, .0, .75) + .08 * smooth(t, .80, 1.0)
    return w, h


def almond(t, ax, ay, p=1.75):
    """t 0..1 from the widest point (ax,0) to the tip (0,ay)."""
    y = np.sin(t * np.pi / 2) ** 1.15
    return ax * (1 - y ** p), ay * y


LOW = -.10                                         # the widest point sits below centre


def leaf(t, sy, j):
    """Aperture outline: a long drawn-out tip above, a rounder one below."""
    ax, ay = openness(j)
    xu, yu = almond(t, ax, ay - LOW, 1.45)
    xl, yl = almond(t, ax, ay * .92 + LOW, 2.1)
    return np.where(sy > 0, xu, xl), np.where(sy > 0, yu + LOW, yl - LOW)


def leaf_width(y, j):
    """Half width of the aperture at height y (cell units), <0 outside."""
    ax, ay = openness(j)
    q = np.asarray(y, float) - LOW
    up = 1 - np.clip(q / (ay - LOW), 0, 1) ** 1.45
    lo = 1 - np.clip(-q / (ay * .92 + LOW), 0, 1) ** 2.1
    return ax * np.where(q > 0, up, lo)


def cell_loop(n):
    """Rhombus loop as (sign x, sign y, t) running counter-clockwise from +x corner."""
    t = np.linspace(0, 1, n + 1)[:-1]
    sx = np.concatenate([np.full(n, 1), np.full(n, -1), np.full(n, -1), np.full(n, 1)])
    sy = np.concatenate([np.full(n, 1), np.full(n, 1), np.full(n, -1), np.full(n, -1)])
    tt = np.concatenate([t, 1 - t, t, 1 - t])
    return sx, sy, tt


def petal(y, d):
    """The last row is not held by anything above it: its tips lengthen and lift."""
    q = np.clip(y, 0, 1)
    return y + 1.15 * q ** 3, d + 1.9 * q ** 2.2


def dome_gore(dome, n=12, fine=True):
    """One of the N identical slices of the shell. Slots: 0 stone, 1 gold."""
    M = Mesh()
    prof, pm = moulding(fine)
    sx, sy, t = cell_loop(n)
    for j in range(1, ROWS):
        thc, uc = (j % 2) * np.pi / N, dome.u0 + j * dome.D
        bl, ins, d = prof[:, 0][None], prof[:, 1][None], prof[:, 2][None]
        rx, ry = (1 - t)[:, None] * (1 - ins), t[:, None] * (1 - ins)
        alx, aly = leaf(t, sy, j)
        x = sx[:, None] * (rx * (1 - bl) + alx[:, None] * bl)
        y = sy[:, None] * (ry * (1 - bl) + aly[:, None] * bl)
        d = np.broadcast_to(d, x.shape)
        if j == ROWS - 1:
            y, d = petal(y, d)
        P = dome.at(thc + x * np.pi / N, uc + y * dome.D, d)
        cum = np.concatenate([[0], np.cumsum(np.hypot(np.diff(prof[:, 0]) * .6 + np.diff(prof[:, 1]), np.diff(prof[:, 2])))])
        U = np.broadcast_to(t[:, None], x.shape)
        V = np.broadcast_to(cum[None], x.shape)
        M.grid(P, pm, np.stack([U, V + j * 10], -1), close_u=True)
    # crown: close the exposed upper edges of the last row, outside to inside
    j = ROWS - 1
    thc, uc = (j % 2) * np.pi / N, dome.u0 + j * dome.D
    tt = np.linspace(0, 1, 2 * n + 1)
    x = 1 - 2 * tt; y = 1 - np.abs(x)
    ds = np.array([.270, .27, -.20, -.676, -.676])
    push = np.array([0, .035, .06, .035, 0])
    P = []
    for dd, p in zip(ds, push):
        yy, d2 = petal(y, np.full_like(x, dd))
        P.append(dome.at(thc + x * np.pi / N, uc + (yy + p) * dome.D, d2))
    P = np.stack(P, 1)
    M.grid(P, 0, np.stack([np.broadcast_to(tt[:, None], P.shape[:2]), np.broadcast_to(ds[None], P.shape[:2])], -1), flip=True)
    # row 0: pointed arch and columns
    _arch(M, dome, prof, pm, n)
    return M


ARCH_X, ARCH_Y = .80, .85


def _arch(M, dome, prof, pm, n):
    ub = np.interp(-1.3, dome.z, dome.u)
    tr = np.linspace(0, 1, n + 1)                       # rib: node(0) -> apex(1)
    nc = 14 if n > 8 else 7
    col = np.linspace(0, 1, nc + 1)[1:][::-1]           # column: foot(1) -> node
    s = np.concatenate([-col, tr])
    y_b = np.where(s < 0, s * (dome.u0 - ub) / dome.D, s)
    x_b = np.where(s < 0, 1.0, 1 - np.abs(s))
    ins, bl, d = prof[:, 1][None], prof[:, 0][None], prof[:, 2][None]
    z_here = np.interp(dome.u0 + y_b * dome.D, dome.u, dome.z)
    flare = .075 * np.exp(-np.clip(z_here, 0, None) / .42) * (s < 0)
    ya = np.where(s < 0, y_b, ARCH_Y * np.sin(np.clip(s, 0, 1) * np.pi / 2) ** 1.15)
    xa = np.where(s < 0, ARCH_X, ARCH_X * (1 - np.clip(ya / ARCH_Y, 0, 1) ** 1.6)) - flare
    rx = np.where(s[:, None] < 0, 1 - ins * .98, (1 - np.clip(s, 0, 1))[:, None] * (1 - ins))
    ry = np.where(s[:, None] < 0, y_b[:, None], np.clip(s, 0, 1)[:, None] * (1 - ins))
    k = smooth(s, 0, .22)[:, None]                      # ease the inset from column to rib
    rx = np.where(s[:, None] < 0, rx, rx)
    x = rx * (1 - bl) + xa[:, None] * bl
    y = ry * (1 - bl) + ya[:, None] * bl
    slim = 1 - .34 * smooth(-s, 0, .45)                 # piers taper towards the water
    dd = -.2 + (np.broadcast_to(d, x.shape) + .2) * slim[:, None] + np.sign(d + .2) * flare[:, None] * .9
    cum = np.concatenate([[0], np.cumsum(np.hypot(np.diff(prof[:, 0]) * .6 + np.diff(prof[:, 1]), np.diff(prof[:, 2])))])
    uv = np.stack([np.broadcast_to(s[:, None], x.shape), np.broadcast_to(cum[None], x.shape)], -1)
    for sg in (1, -1):
        P = dome.at(sg * x * np.pi / N, dome.u0 + y * dome.D, dd)
        M.grid(P, 0, uv, flip=(sg < 0))


# ------------------------------------------------------------------ glazing
def bar(M, P, up, w, h, mat=0):
    """Rectangular bar swept along polyline P with 'up' vectors."""
    T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
    B = np.cross(T, up); B /= np.linalg.norm(B, axis=1)[:, None]
    U = np.cross(B, T)
    ring = np.stack([P + B * w / 2 + U * h / 2, P - B * w / 2 + U * h / 2, P - B * w / 2 - U * h / 2, P + B * w / 2 - U * h / 2], 1)
    M.grid(ring, mat, close_v=True, flip=True)
    k = len(P)
    base = M.n - 4 * k
    M.add(np.vstack([ring[0], ring[-1]]), [[0, 1, 2, 3], [7, 6, 5, 4]], mat)


def dome_glazing(dome, seg=6):
    """Glass (slot 1) and the bronze lattice that holds it (slot 0): the dome's own
    lattice again, a few times smaller."""
    M = Mesh()
    dg = -.25
    for j in range(1, ROWS - 1):                    # the crown stays open
        ax, ay = openness(j)
        thc, uc = (j % 2) * np.pi / N, dome.u0 + j * dome.D
        L = float(dome.scale(uc))
        n = int(round(6 - 3 * smooth(j / (ROWS - 1), 0, .8)))
        to = lambda x, y, d=dg: dome.at(thc + np.asarray(x) * np.pi / N, uc + np.asarray(y) * dome.D, np.full(np.shape(x), d))
        yy = np.linspace(-1, 1, 1601)
        w = max(.018, .015 * L); h = w * 2.2
        gy = np.linspace(-ay * .92, ay, 17); gx = leaf_width(gy, j)
        k = np.linspace(-1, 1, 5)
        M.grid(to(k[None] * gx[:, None], np.broadcast_to(gy[:, None], (17, 5))), 1, flip=True)
        for sg in (1, -1):
            for c in range(-n + 1, n):
                xx = sg * (c / n) - sg * yy
                ok = np.abs(xx) < leaf_width(yy, j)
                if ok.sum() < 40:
                    continue
                q = np.linspace(yy[ok][0], yy[ok][-1], seg)
                x = sg * (c / n) - sg * q
                P = to(x, q)
                bar(M, P, to(x, q, dg + .1) - P, w, h)
        t = np.linspace(0, 1, 12)
        for a in (1, -1):
            for b in (1, -1):
                X, Y = leaf(t, np.full(12, b), j)
                P = to(a * X * .985, b * Y * .985)
                bar(M, P, to(a * X * .985, b * Y * .985, dg + .1) - P, w * 2.0, h * 1.5)
    return M


# ------------------------------------------------------------------ solids of revolution etc.
def lathe(M, prof, n=256, mat=0, a0=0.0, a1=2 * np.pi, uvs=1.0):
    prof = np.asarray(prof, float)
    full = abs(a1 - a0 - 2 * np.pi) < 1e-9
    th = np.linspace(a0, a1, n, endpoint=not full)
    P = np.stack([prof[None, :, 0] * np.cos(th)[:, None], prof[None, :, 0] * np.sin(th)[:, None],
                  np.broadcast_to(prof[None, :, 1], (n, len(prof)))], -1)
    cum = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(prof, axis=0).T))])
    uv = np.stack([np.broadcast_to(th[:, None] * prof[:, 0].max(), P.shape[:2]), np.broadcast_to(cum[None], P.shape[:2])], -1)
    return M.grid(P, mat, uv * uvs, close_u=full)


def box(M, c, s, R=None, mat=0, bevel=0.0):
    c, s = np.asarray(c, float), np.asarray(s, float) / 2
    if bevel <= 0:
        v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * s
        f = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
    else:
        b = min(bevel, s.min() * .9)
        v, idx = [], {}
        for x in (-1, 1):
            for y in (-1, 1):
                for z in (-1, 1):
                    for ax in range(3):
                        p = np.array([x, y, z]) * (s - b); p[ax] = np.array([x, y, z])[ax] * s[ax]
                        idx[(x, y, z, ax)] = len(v); v.append(p)
        f = []
        for ax in range(3):
            o = [i for i in range(3) if i != ax]
            for sg in (-1, 1):
                q = []
                for a, b2 in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    k = [0, 0, 0]; k[ax] = sg; k[o[0]] = a; k[o[1]] = b2; q.append(idx[(*k, ax)])
                f.append(q)
            for a in (-1, 1):
                for b2 in (-1, 1):
                    q = []
                    for e, face in ((-1, o[0]), (1, o[0]), (1, o[1]), (-1, o[1])):
                        k = [0, 0, 0]; k[ax] = e; k[o[0]] = a; k[o[1]] = b2; q.append(idx[(*k, face)])
                    f.append(q)
        tri = [[idx[(x, y, z, 0)], idx[(x, y, z, 1)], idx[(x, y, z, 2)]] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        v = np.array(v)
        def orient(fs):
            out = []
            for q in fs:
                p = v[q]; nn = np.cross(p[1] - p[0], p[2] - p[0])
                out.append(q if nn @ p.mean(0) > 0 else q[::-1])
            return np.array(out)
        v2 = v if R is None else v @ np.asarray(R).T
        M.add(v2 + c, orient(f), mat)
        M.add(v2 + c, orient(tri), mat)
        return M
    if R is not None:
        v = v @ np.asarray(R).T
    return M.add(v + c, f, mat)


def tube(M, P, rad, n=8, mat=0, caps=True):
    P = np.asarray(P, float); k = len(P)
    rad = np.broadcast_to(np.asarray(rad, float), (k,))
    T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1)[:, None] + 1e-12
    ref = np.array([0, 0, 1.0]) if abs(T[0, 2]) < .9 else np.array([1.0, 0, 0])
    A = np.zeros_like(P); a = np.cross(T[0], ref); a /= np.linalg.norm(a)
    for i in range(k):
        a = a - T[i] * (a @ T[i]); a /= np.linalg.norm(a) + 1e-12; A[i] = a
    B = np.cross(T, A)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    R = P[:, None] + rad[:, None, None] * (np.cos(th)[None, :, None] * A[:, None] + np.sin(th)[None, :, None] * B[:, None])
    M.grid(R, mat, close_v=True, flip=True)
    if caps:
        for e, sg in ((0, 1), (k - 1, -1)):
            o = M.n
            M.add(np.vstack([R[e], P[e]]), [[i, (i + 1) % n, n][::sg] for i in range(n)], mat)
    return M


# ------------------------------------------------------------------ the cloister
RING_IN, RING_OUT, RING_C = 26.6, 32.2, 29.4
SOFFIT, RING_TOP, DECK = 3.72, 4.02, .40


def fan_column(ribs=12, fine=True):
    """A column that opens into a trumpet, carved with the same crossing spirals as the
    dome. Mesh lines run along both spiral families, so every rib edge is clean."""
    M = Mesh()
    r0, r1 = .135, 2.79
    z0, zs = DECK, 1.50
    ang = np.linspace(0, 1, 900) ** .92 * np.pi / 2
    r = r0 + (r1 - r0) * (1 - np.cos(ang) ** 1.265)
    z = zs + (SOFFIT - zs) * np.sin(ang) ** (2 / 2.25)
    sh = np.linspace(z0, zs, 60)[:-1]
    r = np.concatenate([np.full(59, r0), r]); z = np.concatenate([sh, z])
    v = np.concatenate([[0], np.cumsum(np.hypot(np.diff(r), np.diff(z)) / (.5 * (r[1:] + r[:-1])))])
    v -= v[59]
    tr, tz = np.gradient(r, v), np.gradient(z, v); k = np.hypot(tr, tz)
    step = 2 * np.pi / ribs
    vtop = v[-1]
    fr = np.array([0, .045, .058, .082, .105, .3, .5, .7, .895, .918, .942, .955] if fine else [0, .05, .085, .5, .915, .95])
    lift = lambda f: np.interp(np.minimum(f, 1 - f), [0, .045, .058, .082, .105, .3, .5], [1, .96, .80, .12, 0, -.13, -.18])
    m = len(fr)
    kv = int(np.ceil(vtop / step)) + 1
    va0 = -1.2                                       # ribs start growing out of the shaft
    # tensor grid in the two spiral coordinates a = (th+v)/step, b = (th-v)/step
    cells = [(a, b2) for a in range(-kv - 4, ribs + kv + 5) for b2 in range(-kv - 4, ribs + kv + 5)]
    fa = np.append(fr, 1.0)
    for ca, cb in cells:
        vc = (ca - cb) / 2 * step
        tc = (ca + cb + 1) / 2 * step
        if not (va0 - step < vc < vtop + step) or not (0 <= (tc + 1e-6) < 2 * np.pi):
            continue
        A, B = np.meshgrid(ca + fa, cb + fa, indexing="ij")
        th, vv = (A + B) / 2 * step, (A - B) / 2 * step
        la, lb = lift(np.broadcast_to(fa[:, None] % 1, A.shape)), lift(np.broadcast_to(fa[None, :] % 1, A.shape))
        h = np.where(np.maximum(la, lb) > 0, np.maximum(la, lb), -np.sqrt(np.abs(la * lb)))
        vq = np.clip(vv, va0, vtop)
        rr, zz = np.interp(vq, v, r), np.interp(vq, v, z)
        kr, kz = np.interp(vq, v, tz / k), np.interp(vq, v, -tr / k)
        amp = (.050 * rr ** .8 + .002) * smooth(vq, va0, .8) * smooth(r1 - rr, 0, .16)
        R, Z = rr + h * amp * kr, zz + h * amp * kz
        P = np.stack([R * np.cos(th), R * np.sin(th), Z], -1)
        n0, nn = M.n, len(fa)
        i, j = np.meshgrid(np.arange(nn - 1), np.arange(nn - 1), indexing="ij")
        q = np.stack([i * nn + j, i * nn + j + 1, (i + 1) * nn + j + 1, (i + 1) * nn + j], -1).reshape(-1, 4)
        fl = ((vv <= va0) | (vv >= vtop)).reshape(-1)
        q = q[~fl[q].all(1)]
        if len(q):
            M.add(P.reshape(-1, 3), q, 0, np.stack([th * 2, vv], -1).reshape(-1, 2))
    lathe(M, [(r0 + .0, z0), (r0, np.interp(va0, v, z))], 48, 0)
    lathe(M, [(.17, z0), (.17, z0 + .055), (.16, z0 + .07), (r0, z0 + .075)], 48, 1)
    return M


def cloister():
    """Deck, soffit, roof edge. Slots: 0 stone, 1 bronze, 2 soil, 3 -, 4 timber deck."""
    M = Mesh()
    di, do = RING_IN + .35, RING_OUT - .75                 # the deck stops short of the roof
    dk = [(di + .5, -.9), (di + .5, DECK - .13), (di, DECK - .12), (di - .02, DECK - .10), (di - .02, DECK - .02), (di, DECK),
          (di + .22, DECK), (do - .22, DECK), (do, DECK), (do + .02, DECK - .02), (do + .02, DECK - .10), (do, DECK - .12), (do - .5, DECK - .13), (do - .5, -.9)]
    lathe(M, dk, 336, np.array([0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0]))
    # roof: a very thin edge
    e = .10
    rf = [(RING_OUT, SOFFIT), (RING_OUT + .22, SOFFIT + .09), (RING_OUT + .25, SOFFIT + .11), (RING_OUT + .25, RING_TOP - .02),
          (RING_OUT + .23, RING_TOP), (RING_OUT - .02, RING_TOP), (RING_OUT - .04, RING_TOP - .02), (RING_OUT - .04, RING_TOP - .12)]
    lathe(M, rf, 336)
    ri = [(RING_IN + .04, RING_TOP - .12), (RING_IN + .04, RING_TOP - .02), (RING_IN + .02, RING_TOP), (RING_IN - .23, RING_TOP),
          (RING_IN - .25, RING_TOP - .02), (RING_IN - .25, SOFFIT + .11), (RING_IN - .22, SOFFIT + .09), (RING_IN, SOFFIT)]
    lathe(M, ri, 336)
    lathe(M, [(RING_OUT - .04, RING_TOP - .12), (RING_IN + .04, RING_TOP - .12)], 336, 2)
    # flat soffit between the fans (sits a hair above the trumpets' rim)
    lathe(M, [(RING_IN, SOFFIT), (RING_OUT, SOFFIT)], 336, 0)
    for r, s in ((RING_OUT + .252, 1), (RING_IN - .252, -1)):
        lathe(M, [(r, SOFFIT + .145), (r + s * .012, SOFFIT + .15), (r + s * .012, SOFFIT + .165), (r, SOFFIT + .17)][::s], 336, 1)
    return M


def bay_angles():
    return np.arange(N) * 2 * np.pi / N + np.pi / N
