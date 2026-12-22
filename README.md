# Stillwater

A round library standing in a mountain lake, built around one maple tree. It is an imagined
building: my answer to "the most beautiful building you can personally imagine".

![Stillwater at dusk](renders/dusk.jpg)

| Court | Cloister | Zenith |
|---|---|---|
| ![](renders/court.jpg) | ![](renders/cloister.jpg) | ![](renders/zenith.jpg) |

## The idea

1. **One rule at every scale.** Two families of spirals climb the dome and always cross at the same angle, so
   every cell has the same shape and only its size changes. The same lattice makes the arches, the windows, the bronze
   glazing bars, the cloister vaults and the floor.
2. **What holds it up is what you admire.** The dome is the curve of a hanging chain with a weight at its middle,
   turned upside down: the shape in which stone carries itself in compression.
3. **Light is a building material.** Pale stone by day, a lantern at night, gilded window edges in between.
4. **It needs its place.** The lake completes the form.
5. **A gentle purpose, and a quiet centre.** Books, tables, lamplight, one tree under the open sky.

43.3 m across at the water, 39 m tall, 28 arches, 364 windows, 126 lamps, 76,956 books, 1 tree.

## What is here

| Path | What it is |
|---|---|
| `model/stillwater.blend` | the full scene for Blender 5.3 (dusk lighting, one camera per view) |
| `model/stillwater.glb` | lighter version for any glTF viewer or game engine |
| `renders/` | finished pictures |
| `viewer/` | the live version: orbit it, go inside, change the time of day |
| `stillwater/` | the code that builds everything |

The `.glb` keeps two extra vertex attributes, `_GLOW` (baked lamplight) and `_SKY` (baked sky visibility), which the
viewer mixes for any time of day. Other programs ignore them.

## Rebuild it

```sh
python3.13 -m venv venv && venv/bin/pip install bpy==5.3.1
venv/bin/python stillwater/render.py dusk dusk,court 48 80 renders      # mood, views, samples, scale %, folder
venv/bin/python stillwater/render.py dusk dusk 6 30 /tmp draft          # quick look
venv/bin/python stillwater/save.py model                                # the .blend
venv/bin/python stillwater/web.py model 40                              # bake light, export the .glb
```

Views: `dusk air arrival cloister court zenith detail`. Moods: `dusk`, `day`.
To see the live version locally, run `python3 -m http.server -d viewer` and open http://localhost:8000
(it loads three.js from a CDN).

The proportions are the constants at the top of `stillwater/geometry.py`. Change `N`, `H_APEX` or `PULL` and the whole
building follows.
