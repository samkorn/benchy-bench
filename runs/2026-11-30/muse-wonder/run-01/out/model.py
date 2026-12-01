"""
3DBenchy - built from memory with CadQuery (OpenCascade).
Units mm. +X bow, +Z up, hull bottom Z=0, stern X=0, centred Y=0.
Overall 60 (X) x 31 (Y) x 48 (Z).
"""
import cadquery as cq
import numpy as np
from scipy.interpolate import PchipInterpolator

# ---------------- hull ----------------
# control stations: x, half-beam, keel z, gunwale (sheer) z
stations = [
    ( 0.0, 10.8,  2.2, 17.4),
    ( 2.0, 13.0,  0.6, 17.1),
    ( 4.0, 14.2,  0.0, 16.9),
    ( 8.0, 15.1,  0.0, 16.7),
    (14.0, 15.5,  0.0, 16.8),
    (22.0, 15.5,  0.0, 17.0),
    (30.0, 15.2,  0.0, 17.4),
    (38.0, 14.4,  0.2, 17.9),
    (44.0, 13.2,  0.8, 18.4),
    (49.0, 11.4,  2.2, 18.9),
    (53.0,  9.4,  4.5, 19.5),
    (56.5,  6.9,  8.0, 20.0),
    (58.5,  4.4, 12.0, 20.4),
    (60.0,  1.0, 15.8, 20.7),
]
_cx = [s[0] for s in stations]
_f = [PchipInterpolator(_cx, [s[i] for s in stations]) for i in (1, 2, 3)]
_xs = np.array([0,1,2,3,4,6,8,11,14,18,22,26,30,34,38,41,44,47,49,51,53,55,56.5,58,58.5,59.3,60.0])
sampled = [(float(x), float(_f[0](x)), float(_f[1](x)), float(_f[2](x))) for x in _xs]

def hull_wire(x, hb, keel, gun):
    d = max(gun - keel, 0.5)
    pts = [
        (-hb,         gun),
        (-hb,         gun - 0.20*d),
        (-hb*0.99,    keel + 0.38*d),
        (-hb*0.94,    keel + 0.16*d),
        (-hb*0.78,    keel + 0.04*d),
        (-hb*0.52,    keel + 0.005*d),
        ( 0.0,        keel),
        ( hb*0.52,    keel + 0.005*d),
        ( hb*0.78,    keel + 0.04*d),
        ( hb*0.94,    keel + 0.16*d),
        ( hb*0.99,    keel + 0.38*d),
        ( hb,         gun - 0.20*d),
        ( hb,         gun),
    ]
    return cq.Workplane("YZ", origin=(x, 0, 0)).polyline(pts).close().val()

def box(x0, y0, z0, lx, ly, lz):
    return cq.Solid.makeBox(lx, ly, lz, cq.Vector(x0, y0, z0))

def cyl(r, h, base, direction=(0, 0, 1)):
    return cq.Solid.makeCylinder(r, h, cq.Vector(*base), cq.Vector(*direction))

hull = cq.Solid.makeLoft([hull_wire(*s) for s in sampled], True)
# end caps: thin prisms of the end sections, fused inwards
cap_bow = cq.Solid.makeLoft([hull_wire(*sampled[-1]),
                             hull_wire(59.4, sampled[-1][1], sampled[-1][2], sampled[-1][3])], True)
cap_stern = cq.Solid.makeLoft([hull_wire(*sampled[0]),
                               hull_wire(0.6, sampled[0][1], sampled[0][2], sampled[0][3])], True)
hull = hull.fuse(cap_bow, cap_stern)

# ---- deck well: cut interior, leaving gunwale rim ----
cut_wires = []
for (x, hb, keel, gun) in sampled:
    hb_in = hb - 2.0
    if hb_in < 1.2 or x < 0.5 or x > 56.0:
        continue
    zbot, ztop = gun - 2.1, gun + 5.0
    pts = [(-hb_in, ztop), (-hb_in, zbot), (hb_in, zbot), (hb_in, ztop)]
    cut_wires.append(cq.Workplane("YZ", origin=(x + 0.6, 0, 0)).polyline(pts).close().val())
hull = hull.cut(cq.Solid.makeLoft(cut_wires, True))

DECK = 14.9   # deck-floor level amidships

# ---------------- bridge / cabin ----------------
cabin = box(25.0, -9.0, DECK - 1.5, 20.0, 18.0, 20.3)   # top 33.7, front x=45
cabin = cabin.cut(box(26.6, -7.4, DECK + 0.7, 16.8, 14.8, 20.0))  # hollow interior
for yc in (-4.2, 4.2):                                   # front windows
    cabin = cabin.cut(box(42.5, yc - 2.5, 26.5, 3.8, 5.0, 5.5))
for sgn in (-1, 1):                                      # side window + doorway
    y0 = 6.8 if sgn > 0 else -10.0
    cabin = cabin.cut(box(37.5, y0, 26.5, 5.0, 3.2, 5.5))     # window
    cabin = cabin.cut(box(27.0, y0, DECK + 0.5, 4.6, 3.2, 17.0))  # doorway
cabin = cabin.cut(box(23.8, -2.5, 26.5, 3.8, 5.0, 5.5))  # rear window

# ---------------- roof ----------------
roof = (cq.Workplane("XY", origin=(0, 0, 33.7))
        .center(35.0, 0).rect(26.0, 21.0).extrude(2.8)   # top 36.5
        .edges("|Z").fillet(2.5).val())                  # top 35.0

# ---------------- chimney ----------------
chimney = cyl(3.7, 16.0, (27.0, 0, 32.0), (0, 0, 1))     # top 48.0, dia 7.4
chimney = chimney.cut(cyl(2.1, 8.0, (27.0, 0, 48.1), (0, 0, -1)))  # bore

# ---------------- cargo box on aft deck ----------------
cargo = box(6.5, -4.8, DECK - 0.5, 12.5, 9.6, 6.0)       # top 18.3
cargo = cargo.cut(box(8.0, -3.3, DECK + 1.7, 9.5, 6.6, 5.5))

result = hull.fuse(cabin, roof, chimney, cargo).clean()

# small stern flagpole hole + two bow hawse holes (blind pockets in deck)
for (hx, hy, hr) in [(3.5, 0.0, 1.4), (51.5, -5.2, 1.3), (51.5, 5.2, 1.3)]:
    try:
        result = result.cut(cyl(hr, 5.0, (hx, hy, 19.2), (0, 0, -1))).clean()
    except Exception as e:
        print("hole skipped", hx, hy, e)

shape = cq.Workplane("XY").newObject([result])
cq.exporters.export(shape, "/home/agent/out/benchy.stl",
                    exportType="STL", tolerance=0.08, angularTolerance=0.25)
bb = result.BoundingBox()
print("done", bb.xmin, bb.xmax, bb.ymin, bb.ymax, bb.zmin, bb.zmax,
      "vol", result.Volume(), "solids", len(result.Solids()))
