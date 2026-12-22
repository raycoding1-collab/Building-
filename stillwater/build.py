"""Assembles Stillwater in Blender.   build(mood) -> scene ready to render."""
import bpy, numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geometry as g, interior as I, tree as T, landscape as Ls, blend as b, materials as mt
from mathutils import Vector


def light(name, kind, pos, energy, col, target=None, size=.3, spot=None, blend=.6, coll=None):
    L = bpy.data.lights.new(name, kind); L.energy = energy; L.color = col
    if kind == "SPOT":
        L.spot_size, L.spot_blend = spot, blend; L.shadow_soft_size = size
    elif kind == "POINT":
        L.shadow_soft_size = size
    elif kind == "AREA":
        L.size = size
    o = bpy.data.objects.new(name, L); coll.objects.link(o); o.location = pos
    if target is not None:
        o.rotation_euler = (Vector(target) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
    return o


def build(mood="dusk", draft=False, surroundings=True, cell_n=14, web=False):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    L = mt.Library(mood)
    C = {k: b.collection(k) for k in ("Dome", "Cloister", "Library", "Tree", "Approach", "People", "Landscape", "Lights")}
    dome = g.Dome()
    if web:                                               # lighter meshes for real-time use
        cell_n, draft = 6, True
    elif draft:
        cell_n = 8
    turn = np.arange(g.N) * 2 * np.pi / g.N

    # ---- dome
    gore = b.to_mesh("Shell gore", g.dome_gore(dome, cell_n, not draft), [L["limestone"], L["gold"]])
    glaz = b.to_mesh("Glazing gore", g.dome_glazing(dome, 3 if web else 6), [L["bronze"], L["pane"]])
    for i, a in enumerate(turn):
        b.obj(f"Shell {i:02d}", gore, C["Dome"], g.rotz(a)); b.obj(f"Glazing {i:02d}", glaz, C["Dome"], g.rotz(a))

    # ---- cloister
    fan = b.to_mesh("Fan column", g.fan_column(12, not draft), [L["pale"], L["bronze"]])
    mead = b.to_mesh("Meadow bay", Ls.meadow_bay(0, 110 if web else 60 if draft else 300, web), [L["grass"], L["flower"]], sharp=0)
    b.obj("Cloister ring", b.to_mesh("Cloister ring", g.cloister(), [L["pale"], L["edge"], L["soil"], L["pale"], L["deck"]]), C["Cloister"])
    for i, a in enumerate(g.bay_angles()):
        b.obj(f"Fan {i:02d}", fan, C["Cloister"], g.rotz(a + np.pi, (g.RING_C * np.cos(a), g.RING_C * np.sin(a), 0)))
        b.obj(f"Meadow {i:02d}", mead, C["Cloister"], g.rotz(turn[i]))

    # ---- library
    K = C["Library"]
    b.obj("Floors", b.to_mesh("Floors", I.floors(), [L["floor"], L["pale"], L["pool"], L["moss"], L["bronze"]]), K)
    b.obj("Gallery", b.to_mesh("Gallery", I.gallery(), [L["pale"], L["bronze"], L["strip"]]), K)
    for z, h, sh, tag in ((I.FLOOR, 3.70, 8, "low"), (I.GALLERY, 2.62, 6, "high")):
        fr, pitch = I.bookcase_frame(z, h, sh)
        fm = b.to_mesh(f"Case {tag}", fr, [L["timber"], L["bronze"], L["strip"]])
        bk = [b.to_mesh(f"Books {tag} {s}", I.books(z, h, sh, pitch, s, 2.2 if web else 2.0 if draft else 1.0), [L["books"]]) for s in range(3 if draft else 7)]
        for i, a in enumerate(g.bay_angles()):
            b.obj(f"Case {tag} {i:02d}", fm, K, g.rotz(a)); b.obj(f"Books {tag} {i:02d}", bk[i * 5 % len(bk)], K, g.rotz(a))
    tb = b.to_mesh("Table", I.table_set(), [L["timber"], L["bronze"], L["shade"], L["leather"], L["paper"]])
    for i in range(14):
        if i in (3, 10):                                  # keep the north-south axis open
            pass
        b.obj(f"Table {i:02d}", tb, K, g.rotz((i + .5) * 2 * np.pi / 14))
    b.obj("Lamps", b.to_mesh("Lamps", I.lamps(dome), [L["bronze"], L["globe"]]), K)

    # ---- tree
    tr, _ = T.tree(leaves=15000 if web else 9000 if draft else 46000, sides=6 if web else 9, simple=web)
    b.obj("Maple", b.to_mesh("Maple", tr, [L["bark"], L["leaf"]], sharp=0), C["Tree"])
    gr = np.random.default_rng(4)
    fl = g.Mesh(); k = 160                               # fallen leaves on moss and pool
    r = np.sqrt(gr.random(k)) * 7.4; a = gr.uniform(0, 6.283, k); s = .05
    for x, y, rr, t in zip(r * np.cos(a), r * np.sin(a), r, gr.uniform(0, 6.3, k)):
        z = I.FLOOR - .096 if I.R_ISLE < rr < I.R_POOL else (I.FLOOR + .008 if rr >= I.R_POOL else None)
        if z is None:
            continue
        pts = np.array([[np.cos(q) * w, np.sin(q) * w, 0] for q, w in zip(np.linspace(0, 6.283, 11)[:-1], [1, .35, .9, .3, .6, .22, .6, .3, .9, .35])]) * s
        fl.add(np.vstack([pts, [[0, 0, .006]]]) @ g.rotz(t)[:3, :3].T + [x, y, z], [[i, (i + 1) % 10, 10] for i in range(10)], 0, np.full((11, 2), gr.uniform(.2, .95)))
    b.obj("Fallen leaves", b.to_mesh("Fallen leaves", fl, [L["leaf"]], sharp=0), C["Tree"])

    # ---- approach
    b.obj("Causeway", b.to_mesh("Causeway", I.causeway(), [L["pale"], L["bronze"], L["post"]]), C["Approach"])
    b.obj("Boat", b.to_mesh("Boat", I.boat(), [L["hull"], L["timber"]]), C["Approach"], g.rotz(2.25, (17.5, -34.5, .02)))

    # ---- people
    D = g.DECK
    who = [((.5, -58, D), 1.6), ((-.35, -58.6, D), 1.5), ((-.6, -86, D), 1.62), ((-13.5, -26.6, D), -.4), ((-12.7, -27.0, D), 2.8), ((21.6, -19.6, D), 2.2),
           ((-20.5, -22.0, D), 2.6), ((-1.2, -11.0, I.FLOOR), 1.4), ((6.4, 3.4, I.FLOOR), 3.6), ((-5.4, -5.2, I.FLOOR), .8), ((10.9, 6.0, I.FLOOR), 2.4), ((-9.2, 8.0, I.GALLERY), -.8),
           ((6.2, 10.4, I.GALLERY), -2.0), ((-11.9, 1.8, I.GALLERY), 0.0), ((3.2, -11.7, I.GALLERY), 1.8), ((-7.0, 3.6, I.FLOOR), -.4)]
    coats = [L[c] for c in ("coat0", "coat1", "coat2", "coat3", "skin", "dark")]
    for i, (p, h) in enumerate(who):
        M = g.Mesh(); I.person(M, (0, 0, 0), 0, 1.60 + .05 * (i * 7 % 5), seed=[4, 9, 2, 0, 7, 5, 3, 12, 6, 1, 8, 10, 11, 13, 14, 15][i])
        b.obj(f"Person {i:02d}", b.to_mesh(f"Person {i:02d}", M, coats), C["People"], g.rotz(h, p))

    # ---- landscape
    if surroundings:
        W = C["Landscape"]
        q = np.concatenate([[.01], np.geomspace(20, 5000, 40)])
        lake = g.lathe(g.Mesh(), np.stack([q, 0 * q], -1)[::-1], 128)
        b.obj("Lake", b.to_mesh("Lake", lake, [L["water"]], sharp=0), W)
        b.obj("Terrain", b.to_mesh("Terrain", Ls.terrain(*((150, 420) if draft else (330, 1100))), [L["terrain"]], sharp=0), W)
        con = [b.to_mesh(f"Spruce {s}", Ls.conifer(s), [L["needle"], L["needle"]], sharp=0) for s in range(5)]
        for i, (x, y, z, h) in enumerate(Ls.forest(5000 if draft else 15000)):
            M = g.rotz(i * 2.4, (x, y, z)); M[:3, :3] *= h
            b.obj(f"S{i}", con[i % 5], W, M)
        g3 = np.random.default_rng(21)
        reed = [b.to_mesh(f"Reeds {s}", Ls.blades(70, .55, 1.75, .009, s, .30, 6), [L["reed"]], sharp=0) for s in range(4)]
        st = [b.to_mesh(f"Stone {s}", Ls.stone(s), [L["rock"]], sharp=0) for s in range(5)]
        spots = [(27.5, -104.4), (28.4, -103.2), (29.3, -101.6), (28.2, -101.2), (30.2, -99.6), (31.4, -101.4), (30.6, -103.6), (32.5, -98), (18.2, -104.2), (17.0, -103.2)]
        for x, y in spots:
            for q in range(7):
                M = g.rotz(g3.uniform(0, 6.3), (x + g3.normal(0, .9), y + g3.normal(0, .9), -.12)); M[:3, :3] *= g3.uniform(.6, 1.15)
                b.obj("Reed", reed[g3.integers(4)], W, M)
        for i in range(80):
            x, y = [(30.5, -102), (-61, -70), (-52, -96), (58, -62)][i % 4]; s = g3.uniform(.10, .55) ** 1.3
            M = g.rotz(g3.uniform(0, 6.3), (x + g3.normal(0, 3.4), y + g3.normal(0, 2.4), -.12 * s)); M[:3, :3] *= s
            b.obj("Stone", st[g3.integers(5)], W, M)

    # ---- light
    Q = C["Lights"]; warm, warmer = (1.0, .63, .32), (1.0, .54, .23)
    k = 1.0 if mood == "dusk" else .12
    for i, a in enumerate(g.bay_angles()):
        c, s = np.cos(a), np.sin(a)
        light("Shell wash", "SPOT", (15.6 * c, 15.6 * s, 7.45), 1050 * k, warm, (13.0 * c, 13.0 * s, 22), .25, np.radians(120), .9, Q)
        light("Vault wash", "SPOT", ((g.RING_C + .55) * c, (g.RING_C + .55) * s, g.DECK + .06), 190 * k, warm, ((g.RING_C + .9) * c, (g.RING_C + .9) * s, 4), .06, np.radians(150), .9, Q)
        light("Vault wash", "SPOT", ((g.RING_C - .55) * c, (g.RING_C - .55) * s, g.DECK + .06), 190 * k, warm, ((g.RING_C - .9) * c, (g.RING_C - .9) * s, 4), .06, np.radians(150), .9, Q)
        light("Pier wash", "SPOT", (17.9 * c, 17.9 * s, I.FLOOR + .05), 90 * k, warmer, (17.6 * c, 17.6 * s, 8), .08, np.radians(110), .9, Q)
        light("Outer wash", "SPOT", (25.6 * c, 25.6 * s, g.DECK + .1), 850 * k, (1.0, .70, .42), (17.5 * c, 17.5 * s, 13), .3, np.radians(80), 1.0, Q)
    for a in np.arange(5) * 2 * np.pi / 5 + .4:
        light("Tree wash", "SPOT", (3.6 * np.cos(a), 3.6 * np.sin(a), I.FLOOR + .5), 620 * k, warm, (0, 0, 8.5), .12, np.radians(95), .8, Q)
    if mood == "dusk":
        o = light("Afterglow", "SUN", (0, 0, 50), .75, (1.0, .52, .30), None, coll=Q); o.data.angle = .35; o.visible_glossy = False
        o.rotation_euler = Vector((.60, -.80, -.16)).to_track_quat("-Z", "Y").to_euler()
    else:
        o = light("Sun", "SUN", (0, 0, 50), 4.6, (1.0, .925, .80), None, coll=Q); o.data.angle = .0095
        o.rotation_euler = Vector((-.50, .52, -.69)).to_track_quat("-Z", "Y").to_euler()
    w = bpy.data.worlds.new("Sky"); sc.world = w; w.use_nodes = True
    n = mt.NT(w.node_tree)
    for q in list(n.n):
        n.n.remove(q)
    gp = n.n.new("ShaderNodeGroup"); gp.node_tree = L.sky; n.put(gp.inputs[0], n("ShaderNodeTexCoord", out=0))
    o = n.n.new("ShaderNodeOutputWorld"); n.put(o.inputs[0], n("ShaderNodeBackground", {0: gp.outputs[0], 1: 1.0}))
    w.cycles.sampling_method = "MANUAL"; w.cycles.sample_map_resolution = 512
    return sc, dome


VIEWS = {
    #            position            target          lens  size          exposure
    "dusk":     ((25, -113, 2.7), (3.5, 0, 13.6), 36, (2400, 1350), .35),
    "air":      ((62, -78, 47), (0, -2, 8.5), 40, (2000, 1400), .35),
    "arrival":  ((3.2, -45, 1.95), (-1.2, -10, 9.4), 24, (1600, 2000), .15),
    "cloister": ((11.5, -29.6, 1.95), (-13, -24.4, 3.3), 23, (2000, 1333), .25),
    "court":    ((4.1, -10.7, 2.25), (-.9, 1.5, 9.4), 14, (1600, 2000), .2),
    "zenith":   ((0.9, -7.6, 1.5), (-.1, .6, 30), 13, (1800, 1800), .2),
    "detail":   ((15, -50, 17), (1.5, -14, 16.2), 92, (1600, 1600), .2),
}


DAY = {"dusk": -.45, "air": -.85, "arrival": -.4, "detail": -.5, "cloister": .3, "court": 1.35, "zenith": 1.1}


def camera(sc, view, mood="dusk"):
    p, t, f, res, ex = VIEWS[view]
    ex = DAY[view] if mood == "day" else ex
    c = sc.camera or bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    if sc.camera is None:
        sc.collection.objects.link(c); sc.camera = c
    c.location = p; c.rotation_euler = (Vector(t) - Vector(p)).to_track_quat("-Z", "Y").to_euler()
    c.data.lens = f; c.data.clip_end = 9000; c.data.clip_start = .05
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"; sc.view_settings.exposure = ex
    return c


def quality(sc, samples, scale=100, noise=.02):
    sc.render.engine = "CYCLES"; cy = sc.cycles
    cy.samples = samples; cy.use_adaptive_sampling = True; cy.adaptive_threshold = noise
    cy.use_denoising = True; cy.denoiser = "OPENIMAGEDENOISE"; cy.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    cy.max_bounces = 8; cy.diffuse_bounces = 4; cy.glossy_bounces = 4; cy.transmission_bounces = 6; cy.transparent_max_bounces = 16
    cy.sample_clamp_indirect = 6; cy.caustics_reflective = False; cy.caustics_refractive = False; cy.use_light_tree = True
    sc.render.resolution_percentage = scale; sc.render.use_persistent_data = True
