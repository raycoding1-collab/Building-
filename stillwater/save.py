"""python save.py OUTDIR  ->  stillwater.blend, ready to open and render."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, build as B
out = os.path.abspath(sys.argv[1]); os.makedirs(out, exist_ok=True)
sc, _ = B.build("dusk"); B.quality(sc, 96, 100, .02)
first = None
for v in B.VIEWS:                                          # one camera per view
    sc.camera = None; c = B.camera(sc, v); c.name = "View " + v; first = first or c
sc.camera = first
sc.render.resolution_x, sc.render.resolution_y = B.VIEWS["dusk"][3]; sc.view_settings.exposure = B.VIEWS["dusk"][4]
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, "stillwater.blend"), compress=True)
print("SAVED", os.path.getsize(os.path.join(out, "stillwater.blend")) // 1024, "KB")
