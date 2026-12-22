"""Small helpers that turn geometry.Mesh into Blender objects."""
import bpy, numpy as np
from mathutils import Matrix


def to_mesh(name, M, mats, sharp=32):
    v, f, m, uv = M.arrays() if hasattr(M, "arrays") else M
    v = np.asarray(v, np.float32)
    tri = f[:, 3] < 0
    size = np.where(tri, 3, 4)
    start = np.concatenate([[0], np.cumsum(size)[:-1]])
    mask = np.ones(f.shape, bool); mask[tri, 3] = False
    loops = f[mask]
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(v)); me.vertices.foreach_set("co", v.ravel())
    me.loops.add(len(loops)); me.loops.foreach_set("vertex_index", loops.astype(np.int32))
    me.polygons.add(len(f)); me.polygons.foreach_set("loop_start", start.astype(np.int32))
    me.polygons.foreach_set("material_index", m.astype(np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    lay = me.uv_layers.new(name="UVMap")
    lay.uv.foreach_set("vector", uv[loops].astype(np.float32).ravel())
    for x in mats:
        me.materials.append(x)
    me.update(calc_edges=True)
    me.validate()
    if sharp:
        me.set_sharp_from_angle(angle=np.radians(sharp))
    return me


def obj(name, me, col=None, M=None):
    o = bpy.data.objects.new(name, me)
    (col or bpy.context.scene.collection).objects.link(o)
    if M is not None:
        o.matrix_world = Matrix(np.asarray(M).tolist())
    return o


def collection(name, parent=None):
    c = bpy.data.collections.new(name)
    (parent or bpy.context.scene.collection).children.link(c)
    return c


def weld(me, d=1e-4):
    import bmesh
    b = bmesh.new(); b.from_mesh(me)
    bmesh.ops.remove_doubles(b, verts=b.verts, dist=d)
    b.to_mesh(me); b.free()
