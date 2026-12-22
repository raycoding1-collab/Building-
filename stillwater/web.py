"""Real-time version.   python web.py OUTDIR [samples]

Bakes two kinds of light into the vertices with Cycles and exports a GLB:
  _GLOW  lamplight (all lamps on, black sky)          rgb
  _SKY   how much of an even white sky gets here      rgb
The viewer adds them back together for any time of day. Repeated parts stay shared
meshes (28 nodes, one mesh), so the bake is done once per part: the lamps repeat with
the same 28-fold symmetry as the building.
"""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, numpy as np, build as B, landscape as Ls, geometry as g

out = sys.argv[1]; spp = int(sys.argv[2]) if len(sys.argv) > 2 else 64
t0 = time.time(); say = lambda *a: print("WEB %.0fs" % (time.time() - t0), *a, flush=True)
sc, dome = B.build("dusk", surroundings=False, web=True)
B.quality(sc, spp); sc.cycles.use_adaptive_sampling = False; sc.cycles.use_denoising = False
sc.cycles.max_bounces = 5; sc.render.use_persistent_data = True

# ---- simple exportable stand-ins: base colour, metallic, roughness, emission
SIMPLE = dict(limestone=((.735, .665, .56), 0, .62), pale=((.755, .695, .6), 0, .55), floor=((.62, .56, .47), 0, .25), gold=((1, .62, .24), 1, .3),
              bronze=((.27, .16, .08), .9, .4), pane=((1, .72, .42), 0, .12), timber=((.14, .067, .031), 0, .38), leather=((.23, .085, .035), 0, .45),
              paper=((.8, .74, .62), 0, .8), books=((1, 1, 1), 0, .55), globe=((1, .6, .3), 0, .5), strip=((1, .58, .27), 0, .5), shade=((1, .6, .3), 0, .5),
              post=((1, .58, .27), 0, .5), edge=((1, .6, .32), 0, .5), leaf=((1, 1, 1), 0, .6), bark=((.15, .115, .085), 0, .9), moss=((.085, .13, .028), 0, .95),
              grass=((1, 1, 1), 0, .8), flower=((1, 1, 1), 0, .7), soil=((.075, .085, .03), 0, 1), deck=((.185, .135, .095), 0, .6), pool=((.01, .018, .018), 0, .05),
              coat0=((.3, .045, .03), 0, .9), coat1=((.05, .06, .085), 0, .9), coat2=((.4, .31, .2), 0, .9), coat3=((.1, .115, .09), 0, .9),
              skin=((.42, .25, .17), 0, .8), dark=((.022, .02, .022), 0, .9), hull=((.03, .085, .095), 0, .35))
EMIT = {"globe", "strip", "shade", "post", "edge"}
BOOK = np.array([(.23, .035, .025), (.34, .085, .035), (.52, .27, .085), (.66, .52, .32), (.75, .67, .52), (.24, .13, .065), (.055, .115, .075), (.04, .075, .15), (.075, .16, .205), (.42, .15, .05)])
LEAF = (np.array([0, .35, .62, .85, 1]), np.array([(.30, .018, .012), (.52, .045, .015), (.72, .13, .018), (.85, .30, .035), (.86, .48, .08)]))

simple = {}
for k, (c, m, r) in SIMPLE.items():
    x = bpy.data.materials.new("web_" + k); x.use_nodes = True; p = x.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*c, 1); p.inputs["Metallic"].default_value = m; p.inputs["Roughness"].default_value = r
    if k in EMIT:
        p.inputs["Emission Color"].default_value = (*c, 1); p.inputs["Emission Strength"].default_value = 4
    if k == "pane":
        p.inputs["Alpha"].default_value = .72
    simple[k] = x


def bakemat(name, kind):
    x = bpy.data.materials.new(name); x.use_nodes = True; n = x.node_tree; n.nodes.clear()
    b = n.nodes.new(kind); b.inputs[0].default_value = (.6, .55, .48, 1); o = n.nodes.new("ShaderNodeOutputMaterial"); n.links.new(b.outputs[0], o.inputs[0])
    return x


solid, thin = bakemat("bk_solid", "ShaderNodeBsdfDiffuse"), bakemat("bk_thin", "ShaderNodeBsdfTranslucent")
first = {}
for o in sc.objects:
    if o.type == "MESH":
        first.setdefault(o.data.name, o)
say(len(first), "parts", sum(len(o.data.vertices) for o in first.values()), "vertices")


def smooth_attr(me, A, it):
    e = np.empty(len(me.edges) * 2, np.int32); me.edges.foreach_get("vertices", e); e = e.reshape(-1, 2)
    d = np.bincount(e.ravel(), minlength=len(A))[:, None] + 1e-9
    for _ in range(it):
        S = np.zeros_like(A)
        for q in range(3):
            S[:, q] = np.bincount(e[:, 0], A[e[:, 1], q], len(A)) + np.bincount(e[:, 1], A[e[:, 0], q], len(A))
        A = np.where(d > .5, .5 * A + .5 * S / d, A)
    return A


def bake(tag):
    for name, o in first.items():
        me = o.data; keep = list(me.materials)
        for i, m in enumerate(keep):
            if m.name not in EMIT:
                me.materials[i] = thin if m.name in ("pane", "leaf", "grass") else solid
        at = me.color_attributes.get(tag) or me.color_attributes.new(tag, "FLOAT_COLOR", "POINT")
        me.color_attributes.active_color = at
        for q in bpy.context.selected_objects:
            q.select_set(False)
        o.select_set(True); bpy.context.view_layer.objects.active = o
        bpy.ops.object.bake(type="DIFFUSE", pass_filter={"DIRECT", "INDIRECT"}, target="VERTEX_COLORS", use_clear=True)
        at = me.color_attributes[tag]
        A = np.empty(len(me.vertices) * 4, np.float32); at.data.foreach_get("color", A)
        A = smooth_attr(me, A.reshape(-1, 4)[:, :3].astype(float), 2)
        o["bk" + tag] = 1; store.setdefault(name, {})[tag] = A
        for i, m in enumerate(keep):
            me.materials[i] = m
    say("baked", tag)


store = {}
w = sc.world.node_tree; bg = next(n for n in w.nodes if n.type == "BACKGROUND")
lamps = [o for o in sc.objects if o.type == "LIGHT"]
bg.inputs[1].default_value = 0
for o in lamps:
    if o.data.type == "SUN": o.hide_render = True
bake("_GLOW")
for o in lamps: o.hide_render = True
for k in EMIT:
    m = bpy.data.materials.get(k)
    for n in m.node_tree.nodes:
        if n.type == "EMISSION": n.inputs[1].default_value = 0
for l in list(bg.inputs[0].links): w.links.remove(l)
bg.inputs[0].default_value = (1, 1, 1, 1); bg.inputs[1].default_value = 1
bake("_SKY")

# ---- write colours, swap materials, drop helpers
for name, o in first.items():
    me = o.data; n = len(me.vertices)
    for tag, A in store[name].items():
        me.attributes.remove(me.attributes[tag])
        a = me.attributes.new(tag, "FLOAT_VECTOR", "POINT"); a.data.foreach_set("vector", np.clip(A, 0, 24).astype(np.float32).ravel())
    mats = [m.name for m in me.materials]
    if {"books", "leaf", "grass"} & set(mats):
        nl = len(me.loops); vi = np.empty(nl, np.int32); me.loops.foreach_get("vertex_index", vi)
        uv = np.empty(nl * 2, np.float32); me.uv_layers[0].uv.foreach_get("vector", uv); U = np.zeros((n, 2)); U[vi] = uv.reshape(-1, 2)
        mi = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("material_index", mi)
        lt = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("loop_total", lt); vm = np.zeros(n, int); vm[vi] = np.repeat(mi, lt)
        C = np.ones((n, 4), np.float32)
        for i, m in enumerate(mats):
            q = vm == i
            if m == "books": C[q, :3] = BOOK[(U[q, 0] * 10).astype(int).clip(0, 9)]
            if m == "leaf": C[q, :3] = np.stack([np.interp(U[q, 0], LEAF[0], LEAF[1][:, k]) for k in range(3)], -1)
            if m == "grass":
                f = U[q].sum(1)[:, None] / 2; C[q, :3] = (1 - f) * np.array([.115, .165, .045]) + f * np.array([.34, .30, .115])
            if m == "flower": C[q, :3] = np.array([(.8, .77, .7), (.3, .2, .55), (.62, .42, .7)])[np.digitize(U[q, 0], [.55, .85])]
        a = me.color_attributes.new("Color", "FLOAT_COLOR", "POINT"); a.data.foreach_set("color", C.ravel()); me.color_attributes.active_color = a
    for i, m in enumerate(mats):
        me.materials[i] = simple[m]
for o in lamps:
    bpy.data.objects.remove(o)
for x in simple.values():
    x.name = x.name[4:] if not bpy.data.materials.get(x.name[4:]) else x.name
os.makedirs(out, exist_ok=True)
bpy.ops.export_scene.gltf(filepath=os.path.join(out, "stillwater_raw.glb"), export_format="GLB", export_attributes=True, export_vertex_color="ACTIVE",
                          export_yup=True, export_apply=False, export_animations=False, export_cameras=False, export_lights=False)
say("exported", os.path.getsize(os.path.join(out, "stillwater_raw.glb")) // 1024, "KB")

# ---- the valley, as plain numbers
T = Ls.terrain(90, 300); v, f, _, _ = T.arrays()
F = Ls.forest(3400); F = F[np.hypot(F[:, 0], F[:, 1]) < 1300]
json.dump({"terrain": np.round(v, 1).ravel().tolist(), "nr": 95, "nt": 300, "trees": np.round(F, 1).ravel().tolist()}, open(os.path.join(out, "valley.json"), "w"), separators=(",", ":"))
say("valley", len(v), len(F))
