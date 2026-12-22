"""The tree: space colonisation for the branches, then sprays of leaves on the twigs."""
import numpy as np
from geometry import Mesh, tube


def grow(seed=11, n_attr=2600, base=1.12):
    g = np.random.default_rng(seed)
    # a broad, tiered maple crown: flattened lobes stacked around the trunk
    lobes = [((0, 0, 10.4), (3.2, 3.2, 1.7)), ((2.5, .8, 8.6), (3.0, 2.8, 1.15)), ((-2.6, 1.2, 8.1), (3.0, 2.8, 1.2)),
             ((.4, -2.9, 7.6), (3.0, 2.6, 1.05)), ((-.8, 3.0, 9.2), (2.7, 2.5, 1.1)), ((3.7, -1.9, 6.6), (2.2, 2.0, .75)),
             ((-3.8, -1.6, 6.3), (2.3, 2.1, .75))]
    vol = np.array([a[0] * a[1] * a[2] for _, a in lobes])
    A = []
    for (c, r), k in zip(lobes, (vol / vol.sum() * n_attr).astype(int)):
        d = g.normal(size=(k, 3)); d /= np.linalg.norm(d, axis=1)[:, None]
        A.append(np.array(c) + d * np.array(r) * (g.random((k, 1)) ** (1 / 3)))
    A = np.vstack(A)
    P = [np.array([0, 0, base - .5])]; par = [-1]
    # a slightly leaning, twice-bent trunk
    for z in np.arange(base - .3, 4.4, .2):
        P.append(np.array([.35 * np.sin((z - base) * .75), .22 * np.sin((z - base) * 1.1 + .6) - .1, z])); par.append(len(P) - 2)
    step, infl, kill = .19, 2.6, .42
    P = np.array(P); par = list(par)
    kids = np.zeros(len(P), int)
    for it in range(260):
        if not len(A):
            break
        d2 = ((A[:, None, :] - P[None, 12:, :]) ** 2).sum(-1)
        near = d2.argmin(1); dm = np.sqrt(d2.min(1))
        A_ok = dm < (infl if it > 25 else 6)
        new, np_ = [], []
        for i in np.unique(near[A_ok]):
            v = A[A_ok & (near == i)] - P[12 + i]
            v = (v / (np.linalg.norm(v, axis=1)[:, None] + 1e-9)).sum(0)
            v = v / (np.linalg.norm(v) + 1e-9) + g.normal(0, .14, 3) + [0, 0, -.03]
            q = P[12 + i] + v / np.linalg.norm(v) * step
            new.append(q); np_.append(12 + i)
        if not new:
            break
        P = np.vstack([P, new]); par += np_
        A = A[((A[:, None, :] - np.array(new)[None]) ** 2).sum(-1).min(1) > kill ** 2]
        if len(P) > 9000:
            break
    par = np.array(par)
    # pipe model radii
    r = np.zeros(len(P)); kids = np.bincount(par[1:], minlength=len(P))
    e = 2.08
    acc = np.zeros(len(P))
    for i in range(len(P) - 1, 0, -1):
        if kids[i] == 0:
            acc[i] = .0075 ** e
        r[i] = acc[i] ** (1 / e); acc[par[i]] += acc[i] + 1e-9
    r[0] = r[1]
    r *= .30 / r[1]
    r = np.maximum(r, .006)
    z = P[:, 2] - base
    root = np.arange(len(P)) < 8
    r = np.where(root, r * (1 + .9 * np.exp(-np.clip(z, 0, None) / .22)), r)
    return P, par, r, kids


def tree(seed=11, leaves=46000, sides=9, simple=False):
    """slots: 0 bark, 1 leaf (uv.x = colour, uv.y = height)"""
    g = np.random.default_rng(seed + 1)
    P, par, r, kids = grow(seed)
    M = Mesh()
    child = [[] for _ in P]
    for i in range(1, len(P)):
        child[par[i]].append(i)
    stack = [(0, [0])]
    while stack:
        i, line = stack.pop()
        while child[i]:
            c = sorted(child[i], key=lambda q: -r[q])
            for q in c[1:]:
                stack.append((q, [i, q]))
            i = c[0]; line.append(i)
        if len(line) < 2:
            continue
        R = r[line].copy(); R[0] = min(R[0], R[1] * 1.25) if line[0] else R[0]
        Q = P[line].copy()
        if len(Q) > 4:
            Q[1:-1] = .25 * Q[:-2] + .5 * Q[1:-1] + .25 * Q[2:]
        tube(M, Q, R, max(4, min(sides, int(4 + R.max() * 60))), 0)
    if not leaves:
        return M, P[r < np.quantile(r, .62)]
    tw = np.where((r < np.quantile(r, .62)) & (np.arange(len(P)) > 40))[0]
    pick = tw[g.integers(0, len(tw), leaves)]
    pos = P[pick] + g.normal(0, 1, (leaves, 3)) * [.17, .17, .055] + [0, 0, -.03]
    # a five pointed maple leaf from 5 folded blades
    tip = np.radians([0, 52, -52, 108, -108]); ln = np.array([1, .86, .86, .52, .52])
    V, F = [[0, 0, 0]], []
    for a, l in zip(tip, ln):
        k = len(V); d = np.array([np.cos(a), np.sin(a)]); s = np.array([-d[1], d[0]]) * .17
        V += [[*(d * .42 * l + s), .03], [*(d * l), -.09 * l], [*(d * .42 * l - s), .03]]
        F += [[0, k + 2, k + 1, k]]
    if simple:                                            # one folded blade per leaf
        V = [[-.75, 0, 0], [.05, .62, .06], [1.0, 0, -.12], [.05, -.62, .06]]; F = [[0, 3, 2, 1]]
    V, F = np.array(V, float), np.array(F)
    size = g.uniform(.055, .095, leaves) * (1.35 if simple else 1)
    yaw = g.uniform(0, 2 * np.pi, leaves); tilt = g.normal(.25, .35, leaves); roll = g.normal(0, .35, leaves)
    cy, sy, ct, st, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(tilt), np.sin(tilt), np.cos(roll), np.sin(roll)
    Rz = np.stack([cy, -sy, 0 * cy, sy, cy, 0 * cy, 0 * cy, 0 * cy, 0 * cy + 1], -1).reshape(-1, 3, 3)
    Ry = np.stack([ct, 0 * ct, st, 0 * ct, 0 * ct + 1, 0 * ct, -st, 0 * ct, ct], -1).reshape(-1, 3, 3)
    Rx = np.stack([0 * cr + 1, 0 * cr, 0 * cr, 0 * cr, cr, -sr, 0 * cr, sr, cr], -1).reshape(-1, 3, 3)
    R = Rz @ Ry @ Rx
    W = np.einsum("nij,kj->nki", R, V) * size[:, None, None] + pos[:, None]
    n = len(V)
    f = (np.arange(leaves)[:, None, None] * n + F[None]).reshape(-1, 4)
    c = np.clip(.5 + g.normal(0, .2, leaves) + (pos[:, 2] - 8) * .05, 0, .999)
    uv = np.stack([np.repeat(c, n), np.tile(np.hypot(V[:, 0], V[:, 1]), leaves)], -1)
    M.add(W.reshape(-1, 3), f, 1, uv)
    return M, pos
