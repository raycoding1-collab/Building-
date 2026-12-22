"""Cycles materials, all procedural."""
import bpy


class NT:
    """Tiny wrapper so node graphs read like expressions."""

    def __init__(self, tree):
        self.t = tree; self.n = tree.nodes; self.l = tree.links

    def __call__(self, kind, inputs=None, out=0, **props):
        nd = self.n.new(kind)
        for k, v in props.items():
            setattr(nd, k, v)
        for k, v in (inputs or {}).items():
            self.put(nd.inputs[k], v)
        nd["_o"] = 1
        return nd.outputs[out]

    def put(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.l.new(v, sock)
        elif isinstance(v, (tuple, list)) and hasattr(sock.default_value, "__len__") and len(sock.default_value) == 4 and len(v) == 3:
            sock.default_value = (*v, 1)
        else:
            sock.default_value = v

    def m(self, op, a, b=0.0, c=None, clamp=False):
        i = {0: a, 1: b}
        if c is not None:
            i[2] = c
        return self("ShaderNodeMath", i, operation=op, use_clamp=clamp)

    def v(self, op, a, b=(0, 0, 0), out=0):
        return self("ShaderNodeVectorMath", {0: a, 1: b}, out=out, operation=op)

    def mix(self, f, a, b, blend="MIX"):
        nd = self.n.new("ShaderNodeMix"); nd.data_type = "RGBA"; nd.blend_type = blend; nd.clamp_factor = True
        self.put(nd.inputs[0], f); self.put(nd.inputs[6], a); self.put(nd.inputs[7], b)
        return nd.outputs[2]

    def ramp(self, f, stops, interp="LINEAR"):
        nd = self.n.new("ShaderNodeValToRGB"); cr = nd.color_ramp; cr.interpolation = interp
        while len(cr.elements) < len(stops):
            cr.elements.new(.5)
        for e, (p, c) in zip(cr.elements, stops):
            e.position = p; e.color = (*c, 1) if len(c) == 3 else c
        self.put(nd.inputs[0], f)
        return nd.outputs[0]

    def step(self, x, a, b):
        return self("ShaderNodeMapRange", {0: x, 1: a, 2: b, 3: 0.0, 4: 1.0}, interpolation_type="SMOOTHSTEP")

    def noise(self, vec, scale, detail=5, rough=.55, dist=0, out=0):
        return self("ShaderNodeTexNoise", {"Vector": vec, "Scale": scale, "Detail": detail, "Roughness": rough, "Distortion": dist}, out=out)

    def xyz(self, vec):
        nd = self.n.new("ShaderNodeSeparateXYZ"); self.put(nd.inputs[0], vec)
        return nd.outputs

    def bump(self, h, strength=.3, dist=.02, normal=None):
        i = {"Height": h, "Strength": strength, "Distance": dist}
        if normal is not None:
            i["Normal"] = normal
        return self("ShaderNodeBump", i)

    def bsdf(self, **kw):
        nd = self.n.new("ShaderNodeBsdfPrincipled")
        for k, v in kw.items():
            self.put(nd.inputs[k.replace("_", " ")], v)
        return nd.outputs[0]


# ------------------------------------------------------------------ sky
def sky_group(mood):
    """Direction -> radiance. Used by the world and, flattened to the horizon, as haze."""
    g = bpy.data.node_groups.new("Sky_" + mood, "ShaderNodeTree")
    g.interface.new_socket("Direction", in_out="INPUT", socket_type="NodeSocketVector")
    g.interface.new_socket("Color", in_out="OUTPUT", socket_type="NodeSocketColor")
    n = NT(g)
    d = n("NodeGroupInput"); d = n.v("NORMALIZE", d)
    x, y, z = n.xyz(d)
    e = n.m("MAXIMUM", z, 0.0)
    if mood == "dusk":
        sun = (-.60, .80, .0)
        base = n.ramp(n.m("POWER", e, .55), [(0, (.330, .330, .445)), (.22, (.235, .285, .445)), (.45, (.120, .190, .370)), (.75, (.060, .100, .225)), (1, (.036, .066, .160))])
        a = n.m("MAXIMUM", n.v("DOT_PRODUCT", d, sun, out=1), 0.0)
        band = n.m("EXPONENT", n.m("MULTIPLY", e, -6.5))
        glow = n.m("MULTIPLY", n.m("POWER", a, 3.0), band)
        core = n.m("MULTIPLY", n.m("POWER", a, 26.0), n.m("EXPONENT", n.m("MULTIPLY", e, -12.0)))
        c = n.mix(n.m("MULTIPLY", glow, .85), base, (.93, .47, .29))
        c = n.mix(1.0, c, n.mix(core, (0, 0, 0), (1.5, .62, .20)), "ADD")
        # high cirrus: long soft streaks lit from below
        pv = n("ShaderNodeCombineXYZ", {0: n.m("DIVIDE", x, n.m("ADD", e, .16)), 1: n.m("DIVIDE", y, n.m("ADD", e, .16)), 2: 0.0})
        q = n("ShaderNodeMapping", {"Vector": pv, "Rotation": (0, 0, .5), "Scale": (.42, 1.7, 1)})
        w = n.noise(q, 1.15, 9, .60, .5)
        w2 = n.noise(pv, .42, 3, .5)
        cl = n.m("MULTIPLY", n.step(w, .50, .80), n.step(w2, .42, .66))
        cl = n.m("MULTIPLY", cl, n.step(e, .015, .13))
        lit = n.mix(n.m("MULTIPLY", n.m("POWER", a, 1.5), n.m("EXPONENT", n.m("MULTIPLY", e, -2.0))), (.30, .31, .43), (1.12, .52, .40))
        c = n.mix(n.m("MULTIPLY", cl, .72), c, lit)
    else:
        sun = (.50, -.52, .69)
        base = n.ramp(n.m("POWER", e, .55), [(0, (.80, .88, .98)), (.25, (.56, .72, .95)), (.55, (.27, .46, .82)), (1, (.11, .24, .60))])
        a = n.m("MAXIMUM", n.v("DOT_PRODUCT", d, sun, out=1), 0.0)
        c = n.mix(n.m("MULTIPLY", n.m("POWER", a, 12.0), .5), base, (1.25, 1.12, .92))
        pv = n("ShaderNodeCombineXYZ", {0: n.m("DIVIDE", x, n.m("ADD", e, .14)), 1: n.m("DIVIDE", y, n.m("ADD", e, .14)), 2: 0.0})
        w = n.noise(pv, .62, 10, .56, .25)
        cl = n.m("MULTIPLY", n.step(w, .50, .72), n.step(e, .01, .12))
        c = n.mix(n.m("MULTIPLY", cl, .85), c, (1.10, 1.09, 1.08))
    o = n.n.new("NodeGroupOutput"); n.put(o.inputs[0], c)
    return g


class Library:
    def __init__(self, mood="dusk"):
        self.mood, self.sky, self.cache = mood, sky_group(mood), {}

    def new(self, name):
        x = bpy.data.materials.new(name)
        x.use_nodes = True
        n = NT(x.node_tree)
        for q in list(n.n):
            n.n.remove(q)
        return x, n

    def done(self, x, n, sh, haze=False, disp=None):
        if haze:
            cam = n("ShaderNodeCameraData", out=2)
            z = n.xyz(n("ShaderNodeNewGeometry", out=0))[2]
            inc = n("ShaderNodeNewGeometry", out=4)
            ix, iy, iz = n.xyz(inc)
            dirh = n("ShaderNodeCombineXYZ", {0: n.m("MULTIPLY", ix, -1.0), 1: n.m("MULTIPLY", iy, -1.0), 2: .012})
            grp = n.n.new("ShaderNodeGroup"); grp.node_tree = self.sky; n.put(grp.inputs[0], dirh)
            hz = n.m("EXPONENT", n.m("DIVIDE", n.m("MAXIMUM", z, 0.0), -48.0))          # mist lies low on the lake
            k = (1.6e-4, 1.05e-3) if self.mood == "dusk" else (1.9e-4, 3.5e-4)
            dens = n.m("ADD", k[0], n.m("MULTIPLY", hz, k[1]))
            far = n.m("MAXIMUM", n.m("SUBTRACT", cam, 105.0), 0.0)
            f = n.m("SUBTRACT", 1.0, n.m("EXPONENT", n.m("MULTIPLY", n.m("MULTIPLY", far, dens), -1.0)))
            f = n.m("MULTIPLY", f, .97)
            sh = n("ShaderNodeMixShader", {0: f, 1: sh, 2: n("ShaderNodeEmission", {0: grp.outputs[0], 1: .96})})
        o = n.n.new("ShaderNodeOutputMaterial"); n.put(o.inputs[0], sh)
        return x

    def __getitem__(self, k):
        if k not in self.cache:
            self.cache[k] = getattr(self, "_" + k)(k)
        return self.cache[k]

    # -------------------------------------------------------------- stone family
    def _limestone(self, name, tint=(.735, .665, .560), rough=.62, joints=True):
        x, n = self.new(name)
        p = n("ShaderNodeNewGeometry", out=0)
        big, mid, fine = n.noise(p, .23, 4), n.noise(p, 1.9, 7, .62), n.noise(p, 38, 5, .7)
        c = n.mix(n.step(big, .3, .7), tint, tuple(q * w for q, w in zip(tint, (1.06, 1.05, 1.02))))
        c = n.mix(n.m("MULTIPLY", n.step(mid, .46, .74), .30), c, tuple(q * w for q, w in zip(tint, (.80, .74, .66))))
        vein = n.m("ABSOLUTE", n.m("SUBTRACT", n.noise(p, .9, 8, .6, 1.2), .5))
        c = n.mix(n.m("MULTIPLY", n.m("SUBTRACT", 1.0, n.step(vein, .0, .018)), .20), c, (.52, .44, .35))
        c = n.mix(n.m("MULTIPLY", n.step(fine, .56, .74), .16), c, (.40, .34, .27))
        h = n.m("ADD", n.m("MULTIPLY", fine, .35), n.m("MULTIPLY", mid, .65))
        if joints:
            u = n.xyz(n("ShaderNodeUVMap"))[0]
            fr = n.m("ABSOLUTE", n.m("SUBTRACT", n.m("FRACT", n.m("ADD", n.m("MULTIPLY", u, 2.0), .5)), .5))
            line = n.m("SUBTRACT", 1.0, n.step(fr, .0025, .0055))
            c = n.mix(n.m("MULTIPLY", line, .55), c, (.26, .21, .16)); h = n.m("SUBTRACT", h, n.m("MULTIPLY", line, .9))
        z = n.xyz(p)[2]                                                               # tide line
        wet = n.m("SUBTRACT", 1.0, n.step(n.m("ADD", z, n.m("MULTIPLY", n.m("SUBTRACT", mid, .5), .16)), .02, .30))
        c = n.mix(n.m("MULTIPLY", wet, .75), c, (.125, .120, .080))
        r = n.m("SUBTRACT", rough, n.m("MULTIPLY", wet, .35))
        return self.done(x, n, n.bsdf(Base_Color=c, Roughness=r, Normal=n.bump(h, .28, .012)))

    def _pale(self, k):
        return self._limestone(k, (.755, .695, .600), .55, False)

    def _floor(self, k):
        x, n = self.new(k)
        u, v, _ = n.xyz(n("ShaderNodeUVMap")); p = n("ShaderNodeNewGeometry", out=0)
        v = n.m("MULTIPLY", v, .62)
        a, b = n.m("ADD", u, v), n.m("SUBTRACT", u, v)
        tri = lambda q: n.m("ABSOLUTE", n.m("SUBTRACT", n.m("FRACT", q), .5))         # .5 on a line, 0 mid cell
        ta, tb = tri(a), tri(b)
        edge = n.m("MAXIMUM", ta, tb)
        mid = n.noise(p, 1.4, 8, .62, .6)
        light = n.mix(n.step(mid, .35, .7), (.66, .60, .51), (.58, .50, .41))
        dark = n.mix(n.step(n.noise(p, 2.6, 9, .65, 1.4), .42, .62), (.115, .135, .120), (.20, .22, .19))
        lens = n.m("ADD", n.m("MULTIPLY", ta, ta), n.m("MULTIPLY", tb, tb))
        c = n.mix(n.m("SUBTRACT", 1.0, n.step(lens, .088, .094)), light, dark)
        ln = n.step(edge, .4885, .4915)
        c = n.mix(ln, c, (.62, .40, .18))
        return self.done(x, n, n.bsdf(Base_Color=c, Metallic=ln, Roughness=n.m("ADD", .17, n.m("MULTIPLY", mid, .16)), Coat_Weight=.15, Coat_Roughness=.08))

    # -------------------------------------------------------------- metals, glass, wood
    def _gold(self, k):
        x, n = self.new(k); p = n("ShaderNodeNewGeometry", out=0)
        q = n.noise(p, 5, 6, .65)
        return self.done(x, n, n.bsdf(Base_Color=n.mix(q, (1.0, .66, .26), (.92, .52, .17)), Metallic=1.0, Roughness=n.m("ADD", .20, n.m("MULTIPLY", q, .22)), Normal=n.bump(q, .12, .01)))

    def _bronze(self, k):
        x, n = self.new(k); p = n("ShaderNodeNewGeometry", out=0)
        q = n.noise(p, 3.2, 6, .65)
        return self.done(x, n, n.bsdf(Base_Color=n.mix(q, (.30, .175, .085), (.17, .10, .055)), Metallic=.92, Roughness=.40))

    def _pane(self, k):
        """Thin amber alabaster-glass: part clear, part glowing."""
        x, n = self.new(k); p = n("ShaderNodeNewGeometry", out=0)
        q = n.noise(p, 1.6, 7, .62, .9)
        c = n.mix(n.step(q, .3, .72), (1.0, .80, .52), (.96, .62, .30))
        tr = n("ShaderNodeBsdfTranslucent", {0: c}); cl = n("ShaderNodeBsdfTransparent", {0: n.mix(.5, c, (1, 1, 1))})
        sh = n("ShaderNodeMixShader", {0: n.m("ADD", .30 if self.mood == "dusk" else .12, n.m("MULTIPLY", q, .45)), 1: cl, 2: tr})
        gl = n("ShaderNodeBsdfGlossy", {0: (1, 1, 1), 1: .06})
        fr = n("ShaderNodeFresnel", {0: 1.45})
        return self.done(x, n, n("ShaderNodeMixShader", {0: fr, 1: sh, 2: gl}))

    def _timber(self, k, a=(.185, .088, .040), b=(.090, .042, .021)):
        x, n = self.new(k); p = n("ShaderNodeTexCoord", out=3)
        q = n("ShaderNodeMapping", {"Vector": p, "Scale": (1.2, 9, 9)})
        w = n.noise(q, 2.2, 8, .6, 1.5)
        return self.done(x, n, n.bsdf(Base_Color=n.mix(n.step(w, .3, .7), a, b), Roughness=.36, Normal=n.bump(w, .08, .004), Coat_Weight=.2, Coat_Roughness=.2))

    def _deck(self, k):
        """Weathered larch boards running across the walk."""
        x, n = self.new(k); u, v, _ = n.xyz(n("ShaderNodeUVMap")); p = n("ShaderNodeNewGeometry", out=0)
        b = n.m("MULTIPLY", u, 1 / .16); idx = n.m("FLOOR", b); fr = n.m("ABSOLUTE", n.m("SUBTRACT", n.m("FRACT", b), .5))
        rnd = n("ShaderNodeTexWhiteNoise", {"W": idx}, noise_dimensions="1D")
        gap = n.step(fr, .462, .478)
        gv = n("ShaderNodeCombineXYZ", {0: n.m("MULTIPLY", u, 26.0), 1: n.m("ADD", n.m("MULTIPLY", v, 1.4), n.m("MULTIPLY", rnd, 40.0)), 2: 0.0})
        w = n.noise(gv, 1.0, 7, .62, .6)
        c = n.mix(w, (.125, .085, .056), (.235, .175, .125)); c = n.mix(n.m("MULTIPLY", rnd, .5), c, (.120, .105, .092))
        c = n.mix(gap, c, (.012, .010, .008))
        return self.done(x, n, n.bsdf(Base_Color=c, Roughness=.55, Normal=n.bump(n.m("SUBTRACT", n.m("MULTIPLY", w, .15), gap), .35, .012)))

    def _leather(self, k):
        x, n = self.new(k)
        return self.done(x, n, n.bsdf(Base_Color=(.23, .085, .035), Roughness=.42))

    def _paper(self, k):
        x, n = self.new(k)
        return self.done(x, n, n.bsdf(Base_Color=(.80, .74, .62), Roughness=.8))

    def _books(self, k):
        x, n = self.new(k); u, v, _ = n.xyz(n("ShaderNodeUVMap"))
        pal = [(.0, (.230, .035, .025)), (.10, (.34, .085, .035)), (.20, (.52, .27, .085)), (.30, (.66, .52, .32)), (.40, (.75, .67, .52)),
               (.50, (.24, .13, .065)), (.60, (.055, .115, .075)), (.70, (.040, .075, .150)), (.80, (.075, .16, .205)), (.90, (.42, .15, .05))]
        c = n.ramp(u, pal, "CONSTANT")
        band = n.m("MULTIPLY", n.m("LESS_THAN", n.m("ABSOLUTE", n.m("SUBTRACT", n.m("ABSOLUTE", n.m("SUBTRACT", v, .5)), .31)), .012), n.m("LESS_THAN", n.m("FRACT", n.m("MULTIPLY", u, 37.7)), .55))
        c = n.mix(band, c, (.85, .55, .2))
        return self.done(x, n, n.bsdf(Base_Color=c, Roughness=.55, Metallic=n.m("MULTIPLY", band, .8)))

    # -------------------------------------------------------------- light
    def _emit(self, name, col, s):
        x, n = self.new(name)
        return self.done(x, n, n("ShaderNodeEmission", {0: col, 1: s * (1 if self.mood == "dusk" else .35)}))

    def _globe(self, k): return self._emit(k, (1.0, .58, .25), 34)
    def _strip(self, k): return self._emit(k, (1.0, .56, .24), 9)
    def _shade(self, k): return self._emit(k, (1.0, .60, .28), 38)
    def _post(self, k): return self._emit(k, (1.0, .56, .24), 14)
    def _edge(self, k): return self._emit(k, (1.0, .60, .30), 2.2)

    # -------------------------------------------------------------- living things
    def _leaf(self, k):
        x, n = self.new(k); u = n.xyz(n("ShaderNodeUVMap"))[0]
        c = n.ramp(u, [(0, (.30, .018, .012)), (.35, (.52, .045, .015)), (.62, (.72, .13, .018)), (.85, (.85, .30, .035)), (1, (.86, .48, .08))])
        d = n.bsdf(Base_Color=c, Roughness=.5); t = n("ShaderNodeBsdfTranslucent", {0: n.mix(.35, c, (1, .4, .05))})
        return self.done(x, n, n("ShaderNodeMixShader", {0: .48, 1: d, 2: t}))

    def _bark(self, k):
        x, n = self.new(k); p = n("ShaderNodeNewGeometry", out=0)
        q = n.noise(n("ShaderNodeMapping", {"Vector": p, "Scale": (6, 6, 1.6)}), 3, 8, .7, .6)
        return self.done(x, n, n.bsdf(Base_Color=n.mix(q, (.085, .062, .046), (.21, .165, .125)), Roughness=.85, Normal=n.bump(q, .6, .03)))

    def _moss(self, k):
        x, n = self.new(k); p = n("ShaderNodeNewGeometry", out=0)
        q, f = n.noise(p, 2.2, 6), n.noise(p, 60, 4, .7)
        c = n.mix(q, (.040, .085, .018), (.125, .175, .035))
        c = n.mix(n.step(f, .62, .7), c, (.30, .05, .02))
        return self.done(x, n, n.bsdf(Base_Color=c, Roughness=.95, Sheen_Weight=.4, Normal=n.bump(f, .9, .03)))

    def _grass(self, k, a=(.115, .165, .045), b=(.34, .30, .115)):
        x, n = self.new(k); u, v, _ = n.xyz(n("ShaderNodeUVMap"))
        c = n.mix(n.m("MULTIPLY", n.m("ADD", u, v), .5), a, b)
        return self.done(x, n, n("ShaderNodeMixShader", {0: .35, 1: n.bsdf(Base_Color=c, Roughness=.6), 2: n("ShaderNodeBsdfTranslucent", {0: c})}))

    def _reed(self, k): return self._grass(k, (.060, .075, .028), (.30, .22, .10))

    def _flower(self, k):
        x, n = self.new(k); u = n.xyz(n("ShaderNodeUVMap"))[0]
        return self.done(x, n, n.bsdf(Base_Color=n.ramp(u, [(0, (.80, .77, .70)), (.55, (.30, .20, .55)), (.85, (.62, .42, .70))], "CONSTANT"), Roughness=.7))

    def _soil(self, k):
        x, n = self.new(k); p = n("ShaderNodeNewGeometry", out=0)
        return self.done(x, n, n.bsdf(Base_Color=n.mix(n.noise(p, 6), (.045, .055, .020), (.11, .125, .045)), Roughness=1.0))

    # -------------------------------------------------------------- landscape
    def _terrain(self, k):
        x, n = self.new(k); g = n("ShaderNodeNewGeometry", out=0); z = n.xyz(g)[2]
        nz = n.xyz(n("ShaderNodeNewGeometry", out=1))[2]
        a, b = n.noise(g, .012, 8, .6), n.noise(g, .11, 7, .65)
        grass = n.mix(a, (.040, .058, .022), (.105, .100, .040))
        rock = n.mix(b, (.105, .102, .108), (.235, .222, .212))
        sl = n.m("SUBTRACT", 1.0, n.step(n.m("ADD", nz, n.m("MULTIPLY", n.m("SUBTRACT", b, .5), .3)), .62, .84))
        rk = n.m("MAXIMUM", sl, n.step(n.m("ADD", z, n.m("MULTIPLY", a, 260.0)), 330, 520))
        c = n.mix(rk, grass, rock)
        sn = n.m("MULTIPLY", n.step(n.m("ADD", z, n.m("MULTIPLY", n.m("SUBTRACT", b, .5), 150.0)), 330, 520), n.step(nz, .50, .74))
        c = n.mix(sn, c, (.80, .82, .86))
        beach = n.m("SUBTRACT", 1.0, n.step(n.m("ADD", z, n.m("MULTIPLY", b, .6)), .55, 1.2))
        c = n.mix(beach, c, n.mix(n.noise(g, 1.7, 5), (.09, .085, .075), (.21, .20, .18)))
        return self.done(x, n, n.bsdf(Base_Color=c, Roughness=.9, Normal=n.bump(b, .5, 2.0)), haze=True)

    def _needle(self, k):
        x, n = self.new(k); r = n("ShaderNodeObjectInfo", out=5)
        return self.done(x, n, n.bsdf(Base_Color=n.mix(r, (.013, .028, .017), (.034, .055, .026)), Roughness=.8), haze=True)

    def _rock(self, k):
        x, n = self.new(k); p = n("ShaderNodeNewGeometry", out=0); z = n.xyz(p)[2]
        q = n.noise(p, 2.4, 8, .66)
        c = n.mix(q, (.070, .068, .064), (.215, .205, .190))
        wet = n.m("SUBTRACT", 1.0, n.step(z, .03, .12))
        return self.done(x, n, n.bsdf(Base_Color=n.mix(n.m("MULTIPLY", wet, .7), c, (.02, .022, .02)), Roughness=n.m("SUBTRACT", .7, n.m("MULTIPLY", wet, .5)), Normal=n.bump(q, .5, .03)))

    def _water(self, k):
        x, n = self.new(k); p = n("ShaderNodeNewGeometry", out=0)
        cam = n("ShaderNodeCameraData", out=2)
        q = n("ShaderNodeMapping", {"Vector": p, "Rotation": (0, 0, .35), "Scale": (.55, 1.5, 1)})
        h = n.m("ADD", n.m("MULTIPLY", n.noise(q, .55, 3, .5, .3), .70), n.m("MULTIPLY", n.noise(q, 3.1, 3, .55), .05))
        breeze = n.step(n.noise(p, .021, 3, .5), .47, .66)                             # patches of breeze on still water
        st = n.m("MULTIPLY", n.m("ADD", .10, n.m("MULTIPLY", breeze, .55)), n.m("EXPONENT", n.m("DIVIDE", cam, -260.0)))
        nb = n.bump(h, n.m("MULTIPLY", st, .50), .055)
        gl = n("ShaderNodeBsdfGlossy", {0: (.97, .98, 1.0), 1: n.m("ADD", .008, n.m("MULTIPLY", breeze, .035)), "Normal": nb})
        deep = n("ShaderNodeMixShader", {0: .55, 1: n("ShaderNodeBsdfDiffuse", {0: (.004, .013, .016)}), 2: n("ShaderNodeBsdfTransparent", {0: (.30, .46, .42)})})
        return self.done(x, n, n("ShaderNodeMixShader", {0: n("ShaderNodeFresnel", {0: 1.333, "Normal": nb}), 1: deep, 2: gl}), haze=True)

    def _pool(self, k):
        x, n = self.new(k); p = n("ShaderNodeNewGeometry", out=0)
        nb = n.bump(n.noise(p, 1.6, 2), .025, .02)
        gl = n("ShaderNodeBsdfGlossy", {0: (1, 1, 1), 1: .004, "Normal": nb})
        return self.done(x, n, n("ShaderNodeMixShader", {0: n("ShaderNodeFresnel", {0: 1.5, "Normal": nb}), 1: n("ShaderNodeBsdfDiffuse", {0: (.006, .012, .012)}), 2: gl}))

    # -------------------------------------------------------------- people, boat
    def _cloth(self, name, c):
        x, n = self.new(name)
        return self.done(x, n, n.bsdf(Base_Color=c, Roughness=.9, Sheen_Weight=.3))

    def _coat0(self, k): return self._cloth(k, (.30, .045, .030))
    def _coat1(self, k): return self._cloth(k, (.050, .060, .085))
    def _coat2(self, k): return self._cloth(k, (.40, .31, .20))
    def _coat3(self, k): return self._cloth(k, (.10, .115, .090))
    def _skin(self, k): return self._cloth(k, (.42, .25, .17))
    def _dark(self, k): return self._cloth(k, (.022, .020, .022))
    def _hull(self, k):
        x, n = self.new(k)
        return self.done(x, n, n.bsdf(Base_Color=(.030, .085, .095), Roughness=.32, Coat_Weight=.5))
