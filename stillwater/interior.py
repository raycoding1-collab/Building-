"""Everything a visitor touches: floors, steps, bridges, bookcases, gallery, stairs,
tables, lamps, and the people themselves."""
import numpy as np
from geometry import *

FLOOR, GALLERY = .64, 4.55
R_FLOOR, R_POOL, R_ISLE = 18.7, 6.3, 4.3
CASE_IN, CASE_OUT = 12.4, 17.0


def floors():
    """slots: 0 floor stone (inlaid), 1 step stone, 2 pool water, 3 moss, 4 bronze"""
    M = Mesh()
    # the floor carries the dome's lattice flattened out: uv = (angle, ln r) in cells
    rr = np.geomspace(R_FLOOR - .03, R_POOL + .03, 48)
    lathe(M, np.stack([rr, np.full(48, FLOOR)], -1), 336, 0)
    P = M.v[-1]; st = 2 * np.pi / N
    M.uv[-1] = np.stack([np.repeat(np.arange(336) * 2 * np.pi / 336, 48) / st, np.log(np.hypot(P[:, 0], P[:, 1]) / R_POOL) / st], -1)
    p = [(R_FLOOR - .03, FLOOR), (R_FLOOR, FLOOR - .03)]
    for k in range(1, 5):
        r, z = R_FLOOR + .46 * k, FLOOR - .17 * k
        p += [(r - .46, z), (r - .03, z), (r, z - .03)]
    p += [(p[-1][0], -1.4)]
    lathe(M, p[::-1], 336, 1)
    # pool: rim, wall, water, island kerb, mossy mound
    lathe(M, [(R_POOL + .03, FLOOR), (R_POOL, FLOOR - .03), (R_POOL, FLOOR - .5)], 224, 1)
    lathe(M, [(R_POOL, FLOOR - .10), (R_ISLE, FLOOR - .10)], 224, 2)
    k = [(R_ISLE + .02, FLOOR - .5), (R_ISLE + .02, FLOOR + .10), (R_ISLE - .01, FLOOR + .13), (R_ISLE - .34, FLOOR + .13), (R_ISLE - .37, FLOOR + .10), (R_ISLE - .37, FLOOR)]
    lathe(M, k, 224, 1)
    rr = np.linspace(R_ISLE - .37, .01, 22); th = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    T, R = np.meshgrid(th, rr, indexing="ij")
    h = FLOOR + .06 + .52 * (1 - (R / R_ISLE) ** 2) ** 1.4 + .035 * np.sin(5 * T + R * 2) * np.sin(3 * R) + .02 * np.sin(11 * T - 3 * R)
    M.grid(np.stack([R * np.cos(T), R * np.sin(T), h], -1), 3, close_u=True, flip=False)
    lathe(M, [(R_POOL + .30, FLOOR + .002), (R_POOL + .34, FLOOR + .002)][::-1], 224, 4)
    return M


def bookcase_frame(z0, h, shelves):
    """One radial double-sided case along +x. slots: 0 timber, 1 bronze, 2 light"""
    M = Mesh()
    L, W = CASE_OUT - CASE_IN, .74
    cx = (CASE_IN + CASE_OUT) / 2
    B = .012
    box(M, (cx, 0, z0 + .06), (L, W, .12), mat=0, bevel=B)
    box(M, (cx, 0, z0 + h - .05), (L + .10, W + .10, .10), mat=0, bevel=B)
    box(M, (cx, 0, z0 + h - .125), (L + .04, W + .04, .05), mat=1)
    box(M, (cx, 0, z0 + h / 2), (L - .02, .03, h - .16), mat=0)
    nb = 4
    for k in range(nb + 1):
        x = CASE_IN + .03 + (L - .06) * k / nb
        box(M, (x, 0, z0 + h / 2), (.05 if k in (0, nb) else .035, W, h - .2), mat=0, bevel=.006)
    pitch = (h - .30) / shelves
    for s in range(1, shelves):
        box(M, (cx, 0, z0 + .12 + pitch * s), (L - .06, W - .03, .028), mat=0)
    # rounded reading niche on the court end: a bronze fin and a light line
    box(M, (CASE_IN - .035, 0, z0 + h / 2), (.03, .10, h - .3), mat=1, bevel=.008)
    for sg in (1, -1):
        box(M, (cx, sg * (W / 2 + .035), z0 + h - .165), (L - .1, .022, .022), mat=2)
    return M, pitch


def books(z0, h, shelves, pitch, seed, step=1.0):
    """Individually sized spines; colour index in uv.x. step>1 = coarser."""
    g = np.random.default_rng(seed)
    L, W, nb = CASE_OUT - CASE_IN, .74, 4
    C, S, A, U = [], [], [], []
    for side in (1, -1):
        for b in range(nb):
            x0 = CASE_IN + .03 + (L - .06) * b / nb + .03
            x1 = x0 + (L - .06) / nb - .06
            for s in range(shelves):
                z = z0 + .12 + pitch * s + (.014 if s else 0)
                x = x0 + g.uniform(0, .02)
                fill = x1 - (g.uniform(.05, .35) if g.random() < .3 else 0)
                fam = g.random()
                while x < fill:
                    w = g.uniform(.022, .058) * step
                    if x + w > fill:
                        break
                    hh = min(pitch - .06, pitch * g.uniform(.58, .86)); dp = g.uniform(.2, .27)
                    C.append((x + w / 2, side * (W / 2 - .05 - dp / 2 + g.uniform(-.02, .02)), z + hh / 2))
                    S.append((w - .003, dp, hh)); U.append(np.clip(fam + g.normal(0, .16), 0, .999) if g.random() < .8 else g.random())
                    x += w
    C, S, U = np.array(C), np.array(S) / 2, np.array(U)
    n = len(C)
    base = np.array([[x, y, zz] for x in (-1, 1) for y in (-1, 1) for zz in (-1, 1)], float)
    F = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [1, 5, 7, 3]])
    V = (C[:, None] + S[:, None] * base[None]).reshape(-1, 3)
    f = (np.arange(n)[:, None, None] * 8 + F[None]).reshape(-1, 4)
    uv = np.stack([np.repeat(U, 8), np.tile((base[:, 2] + 1) / 2, n)], -1)
    return Mesh().add(V, f, 0, uv)


def balustrade(M, P, h=1.02, step=.115, mat_rod=1, mat_rail=1, r=.0075):
    """Rods and a rail along polyline P (floor points)."""
    P = np.asarray(P, float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    n = max(2, int(s[-1] / step))
    q = np.linspace(0, s[-1], n)
    Q = np.stack([np.interp(q, s, P[:, i]) for i in range(3)], -1)
    a = np.linspace(0, 2 * np.pi, 5)[:-1]
    ring = np.stack([np.cos(a) * r, np.sin(a) * r, 0 * a], -1)
    V = np.concatenate([Q[:, None] + ring[None], Q[:, None] + ring[None] + [0, 0, h]], 1).reshape(-1, 3)
    f = np.array([[i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i] for i in range(4)])
    M.add(V, (np.arange(n)[:, None, None] * 8 + f[None]).reshape(-1, 4), mat_rod)
    up = np.tile([0, 0, 1.0], (len(P), 1))
    bar(M, P + [0, 0, h], up, .055, .035, mat_rail)
    bar(M, P + [0, 0, .06], up, .02, .02, mat_rail)


def gallery():
    """Ring gallery and two curved stairs. slots: 0 stone, 1 bronze, 2 light"""
    M = Mesh()
    a, b, t = CASE_IN - .75, CASE_OUT + .35, .20
    z = GALLERY
    lathe(M, [(a, z - t), (a - .02, z - t + .03), (a - .02, z - .03), (a, z), (b, z), (b + .02, z - .03), (b + .02, z - t + .03), (b, z - t), (a, z - t)][::-1], 336, 0)
    lathe(M, [(a - .022, z - .13), (a - .032, z - .125), (a - .032, z - .085), (a - .022, z - .08)][::-1], 336, 2)
    # stairs start at +-(pi/2) from the entrance and climb away from it
    n, r0, r1 = 23, a - 1.62, a - .06
    rise = (GALLERY - FLOOR) / n
    span = n * .305 / ((r0 + r1) / 2)
    gaps = []
    for sg in (1, -1):
        base = 0.0 if sg > 0 else np.pi
        ang = lambda q: base + sg * (q * span - span * .5)
        for k in range(n):
            t0, t1 = ang(k / n), ang((k + 1.06) / n)
            zt = FLOOR + rise * (k + 1)
            th = np.linspace(t0, t1, 4)
            o = np.stack([np.stack([r * np.cos(th), r * np.sin(th), np.full(4, zz)], -1) for r, zz in
                          ((r0, zt - .06), (r0, zt - .012), (r0 + .012, zt), (r1 - .012, zt), (r1, zt - .012), (r1, zt - .06))], 1)
            M.grid(o, 0, close_v=True, flip=sg > 0)
            for e, w in ((0, 1), (3, -1)):
                M.add(o[e], [[0, 1, 4, 5][::-w * sg], [1, 2, 3, 4][::-w * sg]], 0)
        # single curved stone stringer underneath
        q = np.linspace(-.01, 1, 50); th = ang(q)
        zc = FLOOR + (GALLERY - FLOOR) * q
        rm = (r0 + r1) / 2
        sec = [(rm - .42, -.08), (rm + .42, -.08), (rm + .30, -.30), (rm - .30, -.30)]
        o = np.stack([np.stack([r * np.cos(th), r * np.sin(th), np.maximum(zc + dz, FLOOR - .05)], -1) for r, dz in sec], 1)
        M.grid(o, 0, close_v=True, flip=sg > 0)
        for r in (r0 + .04, r1 - .04):
            q = np.linspace(.02, 1, 40); th = ang(q)
            balustrade(M, np.stack([r * np.cos(th), r * np.sin(th), FLOOR + rise * .5 + (GALLERY - FLOOR) * q], -1))
        gaps.append(sorted([ang(.93), ang(1.0) + sg * .125]))
    # inner balustrade with gaps where the stairs land
    g0, g1 = gaps
    for s, e in ((g0[1], g1[0]), (g1[1], g0[0] + 2 * np.pi)):
        th = np.linspace(s, e, 160)
        balustrade(M, np.stack([(a + .06) * np.cos(th), (a + .06) * np.sin(th), np.full(160, z)], -1))
    th = np.linspace(0, 2 * np.pi, 337)
    balustrade(M, np.stack([(b - .05) * np.cos(th), (b - .05) * np.sin(th), np.full(337, z)], -1))
    return M


def table_set():
    """Curved reading table with lamps and chairs, along +x. 0 timber 1 bronze 2 light 3 leather 4 paper"""
    M = Mesh()
    r0, r1, sp = 8.35, 9.35, .150
    z = FLOOR + .75
    th = np.linspace(-sp, sp, 22)
    sec = [(r0, z - .045), (r0, z - .008), (r0 + .008, z), (r1 - .008, z), (r1, z - .008), (r1, z - .045)]
    o = np.stack([np.stack([r * np.cos(th), r * np.sin(th), np.full_like(th, zz)], -1) for r, zz in sec], 1)
    M.grid(o, 0, close_v=True, flip=True)
    for e, w in ((0, -1), (-1, 1)):
        M.add(o[e], [[0, 1, 4, 5][::w], [1, 2, 3, 4][::w]], 0)
    for t in (-sp * .82, sp * .82):
        c, s = np.cos(t), np.sin(t)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        box(M, (8.85 * c, 8.85 * s, FLOOR + .352), (.72, .05, .70), R, 0, .01)
    for t in (-sp * .5, sp * .5):
        x, y = 8.85 * np.cos(t), 8.85 * np.sin(t)
        lamp = Mesh()
        lathe(lamp, [(.09, 0), (.09, .008), (.085, .018), (.001, .018)], 24, 1)
        lathe(lamp, [(.007, 0.01), (.007, .40)], 8, 1)
        lathe(lamp, [(.125, .315), (.115, .36), (.075, .405), (.02, .425), (.001, .426)], 28, 1)
        lathe(lamp, [(.121, .316), (.110, .357), (.072, .400), (.001, .415)][::-1], 28, 2)
        M.merge(lamp, rotz(0, (x, y, z)))
    g = np.random.default_rng(3)
    for r, face in ((r0 - .42, 0), (r1 + .42, np.pi)):
        for t in np.linspace(-.72, .72, 3) * sp:
            ch = Mesh()
            box(ch, (0, 0, .44), (.44, .44, .05), mat=3, bevel=.02)
            for a in (-1, 1):
                for b in (-1, 1):
                    tube(ch, [(a * .18, b * .18, .42), (a * .215, b * .205, 0)], [.014, .010], 6, 0)
            q = np.linspace(-1.05, 1.05, 12)
            for zz, w in ((.76, .13), (.60, .035)):
                P = np.stack([-.235 * np.cos(q) + .02, .235 * np.sin(q), np.full(12, zz)], -1)
                bar(ch, P, np.tile([0, 0, 1.0], (12, 1)), .022, w, 0)
            for a in (-1, 1):
                tube(ch, [(-.13, a * .205, .42), (-.11, a * .206, .80)], .012, 6, 0)
            j = g.normal(0, .12)
            M.merge(ch, rotz(t + face + j, (r * np.cos(t), r * np.sin(t), FLOOR)))
    for t, r in ((-.05, 8.62), (.075, 9.06), (.01, 9.10), (-.11, 9.05)):                    # open books
        for sg in (1, -1):
            c, s = np.cos(t), np.sin(t)
            R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, .985, -.17 * sg], [0, .17 * sg, .985]])
            box(M, (r * np.cos(t + sg * .0095), r * np.sin(t + sg * .0095), z + .022), (.24, .165, .018), R, 4)
    return M


def lamp_points(dome, n=170):
    """Hanging lamps on the golden angle, following a smaller chain curve inside the dome."""
    k = np.arange(n) + .5
    r = np.sqrt(k / n) * 11.0
    th = k * np.pi * (3 - np.sqrt(5))
    ok = r > 5.6
    r, th = r[ok], th[ok]
    g = np.random.default_rng(8)
    z = 19.5 - 5.0 * (np.cosh(r / 7.2) - 1) + g.uniform(-1.6, 1.6, len(r))
    zr = np.interp(r, dome.r[::-1], dome.z[::-1]) - .8
    return np.stack([r * np.cos(th), r * np.sin(th), z], -1), zr


def lamps(dome):
    """slots: 0 cable/bronze, 1 glowing glass"""
    M = Mesh()
    P, top = lamp_points(dome)
    g = np.random.default_rng(1)
    a = np.linspace(-np.pi / 2, np.pi / 2, 9)
    for (x, y, z), zt in zip(P, top):
        R = g.uniform(.055, .10)
        lm = Mesh()
        lathe(lm, np.stack([np.maximum(R * np.cos(a), .001), R * np.sin(a)], -1), 14, 1)
        lathe(lm, [(.001, R * 1.32), (.022, R * 1.30), (R * .42, R * .93), (R * .40, R * .90)][::-1], 10, 0)
        M.merge(lm, rotz(0, (x, y, z)))
        tube(M, [(x, y, z + R), (x, y, zt)], .0065, 4, 0, caps=False)
    return M


# ------------------------------------------------------------------ outside
def causeway(y0=-RING_OUT + .71, length=112, w=2.7):
    """Floating slabs from the ring to the shore, and four short bridges to the dome.
    slots: 0 stone, 1 bronze, 2 light"""
    M = Mesh()
    pitch = 2.0
    for k in range(int(length / pitch)):
        y = y0 - pitch * (k + .5)
        box(M, (0, y, DECK - .08), (w, pitch - .045, .16), mat=0, bevel=.015)
        if k % 2 == 0:
            box(M, (0, y - pitch / 2, -.55), (w * .55, .34, 1.62), mat=0, bevel=.02)
        if k % 4 == 1:
            for sg in (1, -1):
                x = sg * (w / 2 - .10)
                box(M, (x, y, DECK + .26), (.055, .055, .52), mat=1, bevel=.006)
                box(M, (x, y, DECK + .475), (.062, .062, .05), mat=2)
    for q in range(4):
        a = q * np.pi / 2
        R = rotz(a)[:3, :3]
        for k in range(3):
            r = 21.05 + 2.0 * (k + .5) - .10
            c = R @ np.array([r, 0, DECK - .08])
            box(M, c, (1.955, 2.5, .16), R, 0, .015)
            if k < 2:
                box(M, R @ np.array([r + 1.0, 0, -.55]), (.34, 1.4, 1.62), R, 0, .02)
    return M


def person(M, pos, heading, h=1.72, seed=0):
    """A quiet, coat-wearing figure. slots 0..3 coats, 4 skin, 5 dark"""
    g = np.random.default_rng(seed)
    P = Mesh(); k = h / 1.74
    coat = int(g.integers(0, 4))
    long = g.uniform(.50, .80)
    stride = g.uniform(.08, .20)
    zs = np.array([long, long + .02, .95, 1.08, 1.25, 1.38, 1.45, 1.49])
    rx = np.array([.150, .158, .135, .128, .150, .145, .085, .055])
    ry = np.array([.200, .208, .170, .160, .205, .205, .110, .058])
    a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    o = np.stack([rx[:, None] * np.cos(a), ry[:, None] * np.sin(a) * (1 + .03 * np.sin(5 * a)), np.repeat(zs[:, None], 16, 1)], -1)
    P.grid(o, coat, close_v=True, flip=True)
    P.add(np.vstack([o[0], [[0, 0, long + .03]]]), [[(i + 1) % 16, i, 16] for i in range(16)], 5)
    q = np.linspace(-np.pi / 2, np.pi / 2, 9)
    hd = Mesh(); lathe(hd, np.stack([np.maximum(.083 * np.cos(q), .001), .118 * np.sin(q)], -1), 14, 4)
    P.merge(hd, rotz(0, (.015, 0, 1.63)))
    hr = Mesh(); lathe(hr, np.stack([np.maximum(.092 * np.cos(q[3:]), .001), .122 * np.sin(q[3:])], -1), 14, 5)
    P.merge(hr, rotz(0, (-.006, 0, 1.645)))
    tube(P, [(.0, 0, 1.44), (.01, 0, 1.56)], [.05, .045], 8, 4)
    for sg in (1, -1):
        s = sg * stride
        tube(P, [(0, sg * .085, long + .1), (s * .5, sg * .085, .46), (s * 1.05 - .02, sg * .08, .07)], [.075, .056, .042], 8, 5)
        box(P, (s * 1.05 + .045, sg * .08, .035), (.25, .085, .07), None, 5, .02)
        b = g.uniform(-.1, .16)
        tube(P, [(0, sg * .205, 1.38), (-s * .4 + .01, sg * .245, 1.12), (-s * .8 + .05 + b * .3, sg * .225, .88)], [.055, .046, .036], 8, coat)
    R = rotz(heading, pos); R[:3, :3] *= k
    M.merge(P, R)


def boat():
    """A small clinker rowing boat, 4.6 m. slots: 0 painted hull, 1 timber"""
    M = Mesh()
    L = 4.6
    s = np.linspace(-1, 1, 33)
    half = .72 * (1 - np.abs(s) ** 2.4 * np.where(s > 0, 1, .55)) ** .8 + .012
    sheer = .46 + .20 * np.abs(s) ** 2.2
    keel = -.13 + .42 * np.clip(np.abs(s) - .55, 0, 1) ** 2 * np.where(s > 0, 2.6, 1.4)
    t = np.linspace(0, 1, 13)
    def shell(d):
        o = []
        for sg in (-1, 1):
            tt = t[::-1] if sg < 0 else t[1:]
            lap = .012 * ((tt * 6) % 1)
            w = (half[:, None] - d) * np.sin(tt * np.pi / 2) ** .72 + lap[None] * (half[:, None] > .1)
            z = keel[:, None] + d + (sheer[:, None] - keel[:, None] - d) * tt[None] ** 1.75
            o.append(np.stack([np.broadcast_to(s[:, None] * L / 2, w.shape), sg * np.maximum(w, .001), z], -1))
        return np.concatenate(o, 1)
    A, B = shell(0), shell(.03)
    M.grid(A, 0); M.grid(B, 1, flip=True)
    for sd in (0, -1):
        M.grid(np.stack([A[:, sd], B[:, sd]], 1), 1, flip=sd == 0)
        bar(M, A[:, sd] + [0, 0, .01], np.tile([0, 0, 1.0], (33, 1)), .05, .035, 1)
    for x, w in ((-1.45, .95), (-.2, 1.30), (1.05, 1.08)):
        box(M, (x, 0, .27), (.26, w, .03), mat=1, bevel=.008)
    for sg in (1, -1):
        tube(M, [(-1.5, sg * .12, .34), (1.0, sg * .30, .36)], .021, 8, 1)
        box(M, (1.25, sg * .315, .365), (.55, .13, .016), mat=1, bevel=.005)
    return M
