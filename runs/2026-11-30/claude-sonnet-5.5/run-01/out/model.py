"""3DBenchy tugboat rebuilt from memory.  Units: mm, real size (60 x 31 x 48).
+X bow, +Z up, hull bottom at Z=0, stern-most point at X=0, centred on Y=0.

Parts
  hull    : lofted sections (round bilge, flat keel, rising "ski-jump" bow, raked transom),
            low bulwark all round and a recessed deck
  cabin   : hollow wheelhouse, 2 front windows, round side portholes, rear doorway
  roof    : flat slab with overhang on all sides
  chimney : slightly tapered stack with collar and blind bore
  fittings: bow bollard and two stern bollards
Pipeline: numpy hull loft -> manifold3d CSG -> trimesh STL export (single watertight solid).
"""
import numpy as np
from scipy.interpolate import PchipInterpolator
import manifold3d as m3d
from manifold3d import Manifold, CrossSection, JoinType
import trimesh

OUT = "/home/agent/out/benchy.stl"

# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def pchip(xs, ys):
    f = PchipInterpolator(np.asarray(xs, float), np.asarray(ys, float), extrapolate=True)
    lo, hi = xs[0], xs[-1]
    return lambda x: f(np.clip(x, lo, hi))

def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)

def from_mesh(verts, tris):
    mesh = m3d.Mesh(vert_properties=np.asarray(verts, np.float32),
                    tri_verts=np.asarray(tris, np.uint32))
    return Manifold(mesh)

def box(x0, x1, y0, y1, z0, z1):
    return Manifold.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))

def cyl(x, y, z0, z1, r0, r1=None, seg=48):
    if r1 is None:
        r1 = r0
    return Manifold.cylinder(z1 - z0, r0, r1, seg).translate((x, y, z0))

def rrect(x0, x1, y0, y1, r, seg=24):
    w, h = x1 - x0, y1 - y0
    cs = CrossSection.square((w - 2 * r, h - 2 * r)).translate((x0 + r, y0 + r))
    return cs.offset(r, JoinType.Round, 2.0, seg)

def rbox(x0, x1, y0, y1, z0, z1, r=1.5, seg=24):
    return Manifold.extrude(rrect(x0, x1, y0, y1, r, seg), z1 - z0).translate((0, 0, z0))

def xz_prism(pts, y0, y1):
    """polygon given in (x,z) extruded along Y from y0..y1"""
    cs = CrossSection([np.asarray(pts, float)])
    s = Manifold.extrude(cs, y1 - y0)            # 2D (u,v) -> (x,y), height along z
    s = s.rotate((90, 0, 0))                     # (x,y,z)->(x,-z,y)  => v->z, h-> -y
    return s.translate((0, y1, 0))

# ----------------------------------------------------------------------------
# hull parameters
# ----------------------------------------------------------------------------
L = 60.0
RIM_H = 2.0          # bulwark height above deck
RIM_T = 1.5          # bulwark thickness

# half-breadth of hull at the rim (plan outline)
y_d = pchip([0, 1, 2.5, 4.5, 7, 10, 16, 24, 32, 40, 46, 52, 56, 58.5, 60],
            [11.0, 12.3, 13.7, 14.8, 15.3, 15.5, 15.5, 15.5, 14.8, 12.7, 10.0, 6.6, 4.0, 2.2, 0.8])
# deck (floor) height
z_deck = pchip([-1, 0, 10, 20, 30, 36, 42, 48, 54, 58, 60],
               [12.2, 12.2, 12.1, 12.1, 12.1, 12.7, 14.2, 16.2, 18.7, 20.4, 21.1])
z_sheer = lambda x: z_deck(x) + RIM_H

def z_keel(x):
    x = np.asarray(x, float)
    x0 = 41.0
    top = z_sheer(60.0) - 7.5
    t = np.clip((x - x0) / (L - x0), 0, 1)
    return top * t ** 2.0

kb_f = pchip([0, 8, 22, 40, 60], [0.52, 0.45, 0.30, 0.20, 0.05])   # flat-bottom half width / rim half width
q_f = pchip([0, 10, 24, 40, 60], [0.45, 0.52, 0.60, 0.76, 0.95])    # side flare exponent (<1: round bilge)
def b_flat(x):
    x = np.asarray(x, float)
    return np.maximum(kb_f(x) * y_d(np.maximum(x, 0)), 0.3)

def q_flare(x):
    return q_f(np.asarray(x, float))

def hull_section(x, M=24):
    s = np.linspace(0, 1, M)
    t = s ** 2.0
    zk, zs = float(z_keel(x)), float(z_sheer(x))
    yd = float(y_d(max(x, 0.0)))
    b = float(b_flat(max(x, 0.0)))
    q = float(q_flare(x))
    Y = b + (yd - b) * t ** q
    Z = zk + t * (zs - zk)
    left = np.stack([-Y[::-1], Z[::-1]], 1)     # top-left -> keel
    right = np.stack([Y, Z], 1)                 # keel -> top-right
    return np.vstack([left, right])             # (2M,2)

def build_hull():
    xs = np.concatenate([np.linspace(-6.35, 55.65, 63), np.linspace(56.5, 60, 8)])   # no station on x=0 (cut plane)
    secs = [hull_section(x) for x in xs]
    n = len(secs[0])
    verts = []
    for x, sec in zip(xs, secs):
        for (y, z) in sec:
            verts.append((x, y, z))
    verts = np.array(verts)
    tris = []
    N = len(xs)
    for i in range(N - 1):
        for k in range(n):
            k2 = (k + 1) % n
            a, b_, c, d = i * n + k, i * n + k2, (i + 1) * n + k2, (i + 1) * n + k
            tris.append((a, b_, c))
            tris.append((a, c, d))
    # caps (convex sections -> fan)
    for k in range(1, n - 1):
        tris.append((0, k + 1, k))                              # stern cap
        tris.append(((N - 1) * n, (N - 1) * n + k, (N - 1) * n + k + 1))  # bow cap
    tris = np.array(tris)
    mesh = trimesh.Trimesh(verts, tris, process=False)
    if mesh.volume < 0:
        tris = tris[:, ::-1]
    return from_mesh(verts, tris)

hull = build_hull()

# inclined transom: cut everything aft of the plane through (0, z=14.0) and (3.5, z=0)
ZT = float(z_sheer(0.0))
TR_TOP, TR_SLOPE = 0.0, 3.5 / ZT
nrm = np.array([1.0, 0.0, TR_SLOPE])          # points forward / up
nrm /= np.linalg.norm(nrm)
off = float(np.dot(nrm, [TR_TOP, 0, ZT]))
hull = hull.trim_by_plane(tuple(nrm), off)

# deck pocket (leave a bulwark all around)
xs_o = np.linspace(0, 60, 121)
yo = y_d(xs_o)
plan = np.vstack([np.stack([xs_o, -yo], 1), np.stack([xs_o[::-1], yo[::-1]], 1)])   # CCW
plan_cs = CrossSection([plan]).offset(-RIM_T, JoinType.Round, 2.0, 32)
plan_cs = plan_cs ^ CrossSection.square((70, 40)).translate((RIM_T + 0.0, -20))
pocket_plan = Manifold.extrude(plan_cs, 40).translate((0, 0, 0))
xx = np.linspace(-2, 62, 65)
prof = np.vstack([np.stack([xx, z_deck(xx)], 1), [[62, 45], [-2, 45]]])
pocket_prof = xz_prism(prof, -20, 20)
pocket = pocket_plan ^ pocket_prof
hull = hull - pocket

# ----------------------------------------------------------------------------
# cabin
# ----------------------------------------------------------------------------
FLOOR = 12.1
CX0, CX1, CHW = 14.0, 36.0, 10.5
WALL = 1.6
ROOF_Z0, ROOF_Z1 = 34.4, 37.0

cab_outer = rbox(CX0, CX1, -CHW, CHW, FLOOR - 1.0, ROOF_Z0 + 0.5, r=1.5)
cab_inner = box(CX0 + WALL, CX1 - WALL, -CHW + WALL, CHW - WALL, FLOOR - 1.5, ROOF_Z0)
cabin = cab_outer - cab_inner
xc = 0.5 * (CX0 + CX1)
zw = 24.0
# side portholes
porthole = Manifold.cylinder(2 * CHW + 4, 3.5, 3.5, 40).translate((0, 0, -CHW - 2)).rotate((-90, 0, 0)).translate((xc + 0.5, 0, zw))
cabin = cabin - porthole
# front windows (two)
for sgn in (-1, 1):
    y0 = 1.5 if sgn > 0 else -1.5 - 6.5
    cabin = cabin - box(CX1 - WALL - 0.5, CX1 + 0.5, y0, y0 + 6.5, 21.0, 29.0)
# rear door
cabin = cabin - box(CX0 - 0.5, CX0 + WALL + 0.5, -5.0, 5.0, FLOOR, 29.0)

# roof
roof = rbox(CX0 - 2.0, CX1 + 2.5, -CHW - 1.5, CHW + 1.5, ROOF_Z0, ROOF_Z1, r=3.0)

# chimney
CHX = 22.5
chim = cyl(CHX, 0, ROOF_Z1 - 0.5, 45.0, 4.5, 3.9) + cyl(CHX, 0, 45.0, 48.0, 4.3, 4.3)
chim = chim - cyl(CHX, 0, 39.0, 48.5, 2.5)

# deck fittings
def deck_z(x):
    return float(z_deck(x))
def bollard(x, y, h, r, rh):
    z0 = deck_z(x)
    return cyl(x, y, z0 - 1, z0 + h, r) + cyl(x, y, z0 + h - 1.0, z0 + h, rh)
fit = bollard(50.5, 0, 4.0, 1.5, 2.2)
for sgn in (-1, 1):
    fit = fit + bollard(5.5, sgn * 8.5, 3.5, 1.3, 1.9)

benchy = hull + cabin + roof + chim + fit
xmin = benchy.bounding_box()[0]
benchy = benchy.translate((-xmin, 0, 0))

# ----------------------------------------------------------------------------
# export
# ----------------------------------------------------------------------------
mesh = benchy.to_mesh()
tm = trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), process=True)
assert tm.is_watertight and tm.volume > 0
tm.export(OUT)
if __name__ == "__main__":
    print("watertight", tm.is_watertight, "volume", tm.volume, "bounds", tm.bounds.tolist())
    print("components", len(tm.split(only_watertight=False)))
    for name, p in [('hull', hull), ('cabin', cabin), ('roof', roof), ('chim', chim), ('fit', fit)]:
        print(name, round(p.volume(), 1))
