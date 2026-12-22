"""The valley: lake bed, far shores, mountains, conifers, reeds, stones, roof meadow."""
import numpy as np
from geometry import *


def _hash(ix, iy, seed):
    h = (ix.astype(np.int64) * 374761393 + iy.astype(np.int64) * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFFFF) / 0xFFFFFF


def noise(x, y, seed=0):
    ix, iy = np.floor(x), np.floor(y); fx, fy = x - ix, y - iy
    ux, uy = fx ** 3 * (fx * (fx * 6 - 15) + 10), fy ** 3 * (fy * (fy * 6 - 15) + 10)
    a, b = _hash(ix, iy, seed), _hash(ix + 1, iy, seed); c, d = _hash(ix, iy + 1, seed), _hash(ix + 1, iy + 1, seed)
    return (a * (1 - ux) + b * ux) * (1 - uy) + (c * (1 - ux) + d * ux) * uy


def fbm(x, y, o=6, seed=0, ridged=False):
    s, a, n = 0, .5, 0
    for k in range(o):
        v = noise(x, y, seed + k)
        if ridged:
            v = (1 - np.abs(2 * v - 1)) ** 2
        s = s + a * v; n += a; a *= .5
        x, y = x * 1.97 * .8 - y * 1.97 * .6 + 17.3, x * 1.97 * .6 + y * 1.97 * .8 + 5.1
    return s / n


def height(x, y):
    """Terrain height in metres; the building sits at the origin, the visitor's shore
    is to the south (-y), the high mountains to the north."""
    r = np.hypot(x, y); th = np.arctan2(y, x)
    # irregular shoreline
    shore = 330 + 120 * fbm(np.cos(th) * 1.7 + 9, np.sin(th) * 1.7 + 4, 4, 3) + 240 * smooth(np.sin(th), .2, 1) - 252 * smooth(-np.sin(th), .55, .98)
    d = r - shore
    low = np.where(d < 0, np.maximum(d * .10, -7), 0)
    k = smooth(d, 0, 900)
    hills = np.clip(d, 0, None) ** .80 * .30 * (.45 + 1.1 * fbm(x / 420, y / 420, 5, 11))
    peak = 900 * smooth(d, 350, 3300) * fbm(x / 1350 + 3.9, y / 1350 + 1.7, 8, 21, True) ** 1.35
    north = .16 + .84 * smooth(np.sin(th - .10), -.35, .75)
    return low + hills * (.25 + .75 * north) + peak * north + np.where(d > 0, .3 * smooth(d, 0, 6), 0) - .12


def terrain(nr=300, nt=900):
    """Polar grid, dense near the lake."""
    M = Mesh()
    r = np.concatenate([[.5, 12, 24, 40, 52], 62 * (5200 / 62) ** np.linspace(0, 1, nr)])
    th = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    T, R = np.meshgrid(th, r, indexing="ij")
    X, Y = R * np.cos(T), R * np.sin(T)
    Z = height(X, Y)
    return M.grid(np.stack([X, Y, Z], -1), 0, np.stack([X, Y], -1) / 100, close_u=True)


def conifer(seed=0, h=1.0, tiers=17, fine=True):
    """Unit-height spruce made of drooping boughs. slots: 0 needles 1 trunk"""
    g = np.random.default_rng(seed)
    M = Mesh()
    tube(M, [(0, 0, -.03), (0, 0, .5), (0, 0, .98)], [.014, .009, .002], 5, 1)
    V, F = [], []
    for t in range(tiers):
        q = (t + g.uniform(-.2, .2)) / tiers
        z = .08 + .90 * q
        L = .20 * (1 - q) ** .85 + .012
        nb = int(9 - 4 * q)
        a0 = g.uniform(0, 6.3)
        for b in range(nb):
            a = a0 + b * 2 * np.pi / nb + g.normal(0, .15)
            l = L * g.uniform(.72, 1.15); w = l * .36
            c, s = np.cos(a), np.sin(a)
            k = len(V)
            dz = -.36 * l
            for u, v, zz in ((0, 0, .012), (.55 * l, w, dz * .45 - .012), (.55 * l, -w, dz * .45 - .012), (l, 0, dz), (.55 * l, 0, dz * .25 + .006)):
                V.append((u * c - v * s, u * s + v * c, z + zz))
            F += [[k, k + 4, k + 1], [k, k + 2, k + 4], [k + 1, k + 4, k + 3], [k + 4, k + 2, k + 3]]
    M.add(np.array(V) , np.array(F), 0)
    return M


def forest(n=9000, seed=5):
    """Positions, heights for conifers: clustered, below the treeline, off steep rock."""
    g = np.random.default_rng(seed)
    out = []
    while sum(map(len, out)) < n:
        m = 60000
        r = 150 * (1100 / 150) ** g.random(m); th = g.uniform(0, 2 * np.pi, m)
        x, y = r * np.cos(th), r * np.sin(th)
        z = height(x, y)
        sl = np.hypot(height(x + 4, y) - z, height(x, y + 4) - z) / 4
        dens = smooth(fbm(x / 130, y / 130, 4, 31), .30, .48) * (1 - smooth(z, 90, 260)) * (1 - smooth(sl, .7, 1.2))
        near = np.hypot(x - 15, y + 120) < 70                         # keep the visitor's shore open
        ok = (z > .8) & (g.random(m) < dens) & ~near
        out.append(np.stack([x, y, z - .3, g.uniform(11, 25, m) * (1 - .35 * smooth(z, 80, 300))], -1)[ok])
    return np.vstack(out)[:n]


def blades(n, spread, h, w, seed, bend=.35, seg=4, lean=.0):
    """A clump of grass or reed blades. uv = (random, height)."""
    g = np.random.default_rng(seed)
    M = Mesh()
    q = np.linspace(0, 1, seg + 1)
    r = spread * np.sqrt(g.random(n)); a = g.uniform(0, 6.283, n)
    P0 = np.stack([r * np.cos(a), r * np.sin(a), 0 * r], -1)
    H = h * g.uniform(.55, 1.1, n); az = g.uniform(0, 6.283, n); bd = bend * g.uniform(.3, 1.3, n)
    D = np.stack([np.cos(az), np.sin(az), 0 * az], -1); S = np.stack([-np.sin(az), np.cos(az), 0 * az], -1)
    x = (H * bd)[:, None] * q[None] ** 2.0; z = H[:, None] * (q[None] - .22 * bd[:, None] * q[None] ** 2)
    c = P0[:, None] + D[:, None] * x[..., None] + np.array([0, 0, 1.0]) * z[..., None] + np.array([lean, 0, 0]) * (H[:, None] * q[None] ** 2)[..., None]
    ww = w * (1 - q[None] ** 1.6) * g.uniform(.7, 1.2, n)[:, None] + w * .04
    L, R = c + S[:, None] * ww[..., None], c - S[:, None] * ww[..., None]
    V = np.stack([L, R], 2).reshape(-1, 3); m = 2 * (seg + 1)
    f = np.array([[2 * k, 2 * k + 1, 2 * k + 3, 2 * k + 2] for k in range(seg)])
    F = (np.arange(n)[:, None, None] * m + f[None]).reshape(-1, 4)
    uv = np.stack([np.repeat(g.random(n), m), np.tile(np.repeat(q, 2), n)], -1)
    return M.add(V, F, 0, uv)


def stone(seed, sub=3):
    """Rounded lake stone from a displaced icosphere-like cube sphere."""
    n = 14
    M = Mesh(); q = np.linspace(-1, 1, n)
    A, B = np.meshgrid(q, q, indexing="ij")
    for ax in range(3):
        for sg in (-1, 1):
            p = np.zeros((n, n, 3)); p[..., ax] = sg; p[..., (ax + 1) % 3] = A * sg; p[..., (ax + 2) % 3] = B
            p /= np.linalg.norm(p, axis=-1)[..., None] ** .82
            k = 1 + .30 * (fbm(p[..., 0] * 1.3 + p[..., 2] * .9 + seed * 7.1 + 40, p[..., 1] * 1.3 - p[..., 2] * .7 + 40, 4, seed) - .5) * 2
            p = p * k[..., None] * np.array([1, .78, .52])
            M.grid(p, 0)
    return M


def meadow_bay(seed=0, n=300, light=False):
    """Planting for one bay of the cloister roof: grasses, sage and white/violet flowers.
    slots 0 grass, 1 flower"""
    g = np.random.default_rng(seed)
    M = Mesh()
    lib = [blades(9 if light else 26, .15 if light else .13, h, .013 if light else .006, s, .45, 2 if light else 3) for s, h in enumerate((.26, .34, .44, .55))]
    for _ in range(n):
        r = g.uniform(RING_IN + .14, RING_OUT - .14); a = g.uniform(-np.pi / N, np.pi / N)
        k = int(np.clip(g.normal(1.2, 1.1), 0, 3))
        T = rotz(g.uniform(0, 6.3), (r * np.cos(a), r * np.sin(a), RING_TOP - .13)); T[:3, :3] *= g.uniform(.8, 1.25)
        M.merge(lib[k], T)
        if g.random() < .5:
            for _ in range(5):
                x, y = r * np.cos(a) + g.normal(0, .09), r * np.sin(a) + g.normal(0, .09)
                z = RING_TOP + g.uniform(.12, .38); s = g.uniform(.012, .022)
                for q in range(3):
                    zz = z - q * s * 1.7
                    M.add(np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0, 0, 1.2], [0, 0, -1.2]]) * s * (1 - .1 * q) + [x, y, zz],
                          [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4], [1, 0, 5], [2, 1, 5], [3, 2, 5], [0, 3, 5]], 1, np.full((6, 2), [g.random(), .5]))
    return M
