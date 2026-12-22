"""python render.py MOOD VIEW[,VIEW..] SAMPLES SCALE% OUTDIR [draft]"""
import sys, time, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, build as B
mood, views, spp, scale, out = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
t = time.time(); sc, dome = B.build(mood, draft="draft" in sys.argv); print("BUILD %.1fs" % (time.time() - t), flush=True)
B.quality(sc, spp, scale, .06 if "draft" in sys.argv else .03)
for v in views:
    t = time.time(); B.camera(sc, v, mood)
    if "crop" in sys.argv:                                 # quick look at part of a full size frame
        x0, x1, y0, y1 = map(float, sys.argv[sys.argv.index("crop") + 1].split(","))
        r = sc.render; r.use_border = r.use_crop_to_border = True
        r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = x0, x1, y0, y1
    sc.render.filepath = os.path.join(out, f"{mood}_{v}.png"); bpy.ops.render.render(write_still=True)
    print("VIEW", v, "%.1fs" % (time.time() - t), flush=True)
