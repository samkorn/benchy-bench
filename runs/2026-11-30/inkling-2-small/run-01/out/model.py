import numpy as np
import cadquery as cq

def smoothstep(t):
    return t*t*(3-2*t)

from scipy.interpolate import PchipInterpolator
_ctrl_x = [0, 4, 10, 18, 27, 34, 41, 47, 52.5, 57, 59.5, 60]
_ctrl_w = [12.9, 14.4, 15.3, 15.5, 15.2, 14.6, 13.0, 10.9, 8.1, 4.9, 2.0, 0.0]
_pchip = PchipInterpolator(_ctrl_x, _ctrl_w)
def half_beam(x):
    return max(0.0, float(_pchip(x)))

def outline_points(scale=1.0, n=220):
    xs = np.linspace(0, 60, n)
    pts = [(x, half_beam(x)*scale) for x in xs]
    pts += [(x, -half_beam(x)*scale) for x in reversed(xs)]
    return pts

def wire_at(z, scale):
    pts = outline_points(scale)
    verts = [cq.Vector(x, y, z) for x, y in pts]
    return cq.Wire.makePolygon(verts, close=True)

z_sections = [(0.0, 0.70), (2.5, 0.80), (6.0, 0.895), (10.0, 0.96), (14.5, 1.0), (16.5, 1.0)]
bent = None
boat = cq.Solid.makeLoft([wire_at(z, s) for z, s in z_sections])

def fuse_solid(base, solid):
    return base.fuse(solid)

def cut_solid(base, solid):
    return base.cut(solid)

# helpers: oriented slabs (rounded rect) for recesses
def rrect_pts(w, h, r, n=6):
    pts = []
    hw, hh = w/2-r, h/2-r
    for cx, cy, a0 in [(hw, hh, 0), (-hw, hh, 90), (-hw, -hh, 180), (hw, -hh, 270)]:
        for i in range(n+1):
            a = np.radians(a0 + 90*i/n)
            pts.append((cx + r*np.cos(a), cy + r*np.sin(a)))
    return pts

def slab(w, h, r, depth):
    verts = [cq.Vector(x, y, 0) for x, y in rrect_pts(w, h, r)]
    wire = cq.Wire.makePolygon(verts, close=True)
    return cq.Solid.extrudeLinear(cq.Face.makeFromWires(wire), cq.Vector(0, 0, depth))

def slab_normal_y(w, h, r, depth):
    return cq.Workplane("XY").add(slab(w, h, r, depth)).rotate((0,0,0),(1,0,0),90).val()

def slab_normal_x(w, h, r, depth):
    return cq.Workplane("XY").add(slab(w, h, r, depth)).rotate((0,0,0),(0,1,0),90).val()

def cyl_normal_y(r, depth):
    return cq.Workplane("XY").add(cq.Solid.makeCylinder(r, depth)).rotate((0,0,0),(1,0,0),90).val()

def cyl_normal_x(r, depth):
    return cq.Workplane("XY").add(cq.Solid.makeCylinder(r, depth)).rotate((0,0,0),(0,1,0),90).val()

# ---------------- bridge ----------------
bridge = (cq.Workplane("XY").box(18.0, 16.2, 13.0, centered=(True, True, True))
          .translate((30.0, 0, 16.5 + 6.5)))
bridge = bridge.edges("|Z").fillet(1.5)
boat = boat.fuse(bridge.val())

# ---------------- roof ----------------
roof = (cq.Workplane("XY").box(21.0, 18.6, 2.7, centered=(True, True, True))
        .translate((30.0, 0, 29.5 + 1.35)))
roof = roof.edges("|Z").fillet(1.4).edges(">Z").fillet(0.7).edges("<Z").fillet(0.7)
boat = boat.fuse(roof.val())

# ---------------- chimney ----------------
boat = boat.fuse(cq.Workplane("XY").center(27.5, 0).circle(4.3).extrude(13.5).translate((0, 0, 31.5)).val())
boat = boat.fuse(cq.Workplane("XY").center(27.5, 0).circle(4.8).extrude(2.3).translate((0, 0, 44.0)).val())
boat = boat.cut(cq.Workplane("XY").center(27.5, 0).circle(2.75).extrude(5.0).translate((0, 0, 42.0)).val())

# ---------------- window / door / porthole recesses (penetrating cutters) ----------------
win_h, win_w, win_r = 4.6, 2.3, 1.1
for side in (1, -1):
    T = 8.6 if side == 1 else -6.1   # spans [6.1,8.6] / mirrored
    for wx in (24.6, 30.0, 35.4):
        cut = cq.Workplane().add(slab_normal_y(win_w, win_h, win_r, 2.5)).translate((wx, T, 23.0)).val()
        boat = boat.cut(cut)
for wy in (-4.1, 4.1):
    cut = cq.Workplane().add(slab_normal_x(2.4, 4.4, 1.1, 2.0)).translate((38.2, wy, 23.0)).val()
    boat = boat.cut(cut)
door = cq.Workplane().add(slab_normal_x(5.2, 8.6, 1.0, 2.2)).translate((19.9, 0, 20.6)).val()
boat = boat.cut(door)
door_win = cq.Workplane().add(slab_normal_x(2.2, 2.4, 0.9, 2.4)).translate((19.9, 0, 24.9)).val()
boat = boat.cut(door_win)
for side in (1, -1):
    T = 16.0 if side == 1 else -13.0
    for px in (11.0, 18.0):
        cut = cq.Workplane().add(cyl_normal_y(1.35, 3.2)).translate((px, T, 9.6)).val()
        boat = boat.cut(cut)
panel = cq.Workplane().add(slab_normal_x(11.0, 4.6, 1.2, 2.2)).translate((-1.1, 0, 11.6)).val()
boat = boat.cut(panel)

# ---------------- deck fittings ----------------
def post(x, y, z0, r, h):
    return cq.Workplane("XY").center(x, y).circle(r).extrude(h + 2.0).translate((0, 0, z0 - 2.0)).val()
boat = boat.fuse(cq.Workplane("XY").center(44.0, 0).circle(2.2).extrude(2.7).translate((0, 0, 15.0)).val())
for y in (-4.5, 4.5):
    boat = boat.fuse(post(49.0, y, 16.5, 1.15, 2.6))
boat = boat.fuse(post(53.5, 0, 16.5, 1.0, 2.2))
for y in (-5.6, 5.6):
    boat = boat.fuse(post(7.0, y, 16.5, 1.15, 2.6))
boat = boat.fuse(post(12.5, 0, 16.5, 1.3, 2.9))

print("volume", boat.Volume())
out = boat.Solids()[0]
print("type", type(boat), boat.ShapeType())
cq.exporters.export(out, "/home/agent/out/benchy.stl")
