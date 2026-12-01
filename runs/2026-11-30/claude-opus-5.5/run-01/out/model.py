# Benchmark tugboat (3DBenchy-style) approximated from memory with numpy + manifold3d.
# Original parametric geometry: waterline-lofted hull, rounded-box cabin/roof/box, cylinder chimney.
# +X bow, +Z up, stern-most point x=0, bottom z=0, centred on y=0. Units: mm.  Run: python model.py
import numpy as np
import manifold3d as m3d
import trimesh

# ---------------------------------------------------------------- helpers
def to_manifold(verts, faces):
    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    tri = verts[faces]
    vol = np.einsum('ij,ij->i', tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6
    if vol < 0:
        faces = faces[:, ::-1].copy()
    mesh = m3d.Mesh(vert_properties=verts.astype(np.float32),
                    tri_verts=faces.astype(np.uint32))
    return m3d.Manifold(mesh)

def loft(rings):
    R = len(rings); N = rings[0].shape[0]
    verts = np.concatenate(rings, axis=0)
    faces = []
    for r in range(R - 1):
        a = r * N; b = (r + 1) * N
        for i in range(N):
            j = (i + 1) % N
            faces.append([a + i, a + j, b + j])
            faces.append([a + i, b + j, b + i])
    cb = len(verts); ct = cb + 1
    verts = np.vstack([verts, rings[0].mean(axis=0), rings[-1].mean(axis=0)])
    for i in range(N):
        j = (i + 1) % N
        faces.append([cb, j, i])
        faces.append([ct, (R - 1) * N + i, (R - 1) * N + j])
    return to_manifold(verts, faces)

def place(u, v, t, axis):
    if axis == 'z': return (u, v, t)
    if axis == 'x': return (t, u, v)
    return (u, t, v)          # axis 'y': poly in (x,z)

def prism(poly, axis, t0, t1):
    poly = np.asarray(poly, float); N = len(poly)
    verts = [place(u, v, t0, axis) for u, v in poly] + [place(u, v, t1, axis) for u, v in poly]
    cu, cv = poly.mean(axis=0)
    verts += [place(cu, cv, t0, axis), place(cu, cv, t1, axis)]
    faces = []
    for i in range(N):
        j = (i + 1) % N
        faces += [[i, j, N + j], [i, N + j, N + i], [2 * N, j, i], [2 * N + 1, N + i, N + j]]
    return to_manifold(verts, faces)

def rrect(u0, u1, v0, v1, r, n=8):
    r = max(min(r, (u1 - u0) / 2 - 1e-3, (v1 - v0) / 2 - 1e-3), 0.01)
    pts = []
    for cu, cv, a0 in [(u1 - r, v1 - r, 0), (u0 + r, v1 - r, 90), (u0 + r, v0 + r, 180), (u1 - r, v0 + r, 270)]:
        for k in range(n + 1):
            a = np.radians(a0 + 90 * k / n)
            pts.append((cu + r * np.cos(a), cv + r * np.sin(a)))
    return np.array(pts)

def circle(cu, cv, r, n=64):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([cu + r * np.cos(a), cv + r * np.sin(a)])

# ---------------------------------------------------------------- hull
L = 60.0; B = 15.5          # length, half beam
Z_MAX = 20.0                 # bow top
X_M = 24.0                   # station of max beam
X_SB = 6.5; Z_TR = 4.5       # flat bottom starts at x=6.5, transom bottom edge at z=4.5
X_BB = 45.0                  # flat bottom ends
B_BOT = 9.5; Z_BIL = 11.0    # bottom half width, bilge height
NS = 3.0; KB = 2.0
Z_DECK = 9.0
T_WALL = 1.2

RAKE = 1.5; Z_STERN = 13.0
def x_aft(z):
    if z >= Z_TR:
        return RAKE * max(0.0, (Z_STERN - z) / (Z_STERN - Z_TR))
    return RAKE + (X_SB - RAKE) * (1 - np.sqrt(max(0.0, 1 - ((Z_TR - z) / Z_TR) ** 2)))

C_STEM = 1.25 * Z_MAX
A_STEM = (L - X_BB) / np.sqrt(1 - ((C_STEM - Z_MAX) / C_STEM) ** 2)
def x_fwd(z):
    z = min(z, Z_MAX)
    return X_BB + A_STEM * np.sqrt(max(0.0, 1 - ((C_STEM - z) / C_STEM) ** 2))

def b_max(z):
    z = min(z, Z_BIL)
    return B_BOT + (B - B_BOT) * np.sqrt(max(0.0, 1 - ((Z_BIL - z) / Z_BIL) ** 2))

def z_top(x):
    return Z_STERN + (Z_MAX - Z_STERN) * np.clip(x / L, 0, 1) ** 2.0

def z_deck(x):
    x = np.asarray(x, float)
    return Z_DECK + 0.010 * np.clip(x - 34.0, 0, None) ** 2

def outline(z, inset=0.0, ns=48, nb=72):
    xa = x_aft(z) + inset
    xf = x_fwd(z) - inset * 1.6
    bm = b_max(z) - inset
    phi = np.linspace(0, np.pi / 2, ns + 1)[1:]
    X = np.cos(phi) ** (2 / NS); Y = np.sin(phi) ** (2 / NS)
    xs = X_M - (X_M - xa) * X; ys = bm * Y
    psi = np.linspace(0, np.pi / 2, nb + 1)[1:-1]
    t = np.sin(psi)
    xb = X_M + (xf - X_M) * t; yb = bm * (1 - t ** KB)
    px = np.concatenate([xs, xb]); py = np.concatenate([ys, yb])
    pts = np.vstack([[xa, 0.0], np.column_stack([px, py]), [xf, 0.0],
                     np.column_stack([px[::-1], -py[::-1]])])
    return pts

def hull_loft(z_levels, inset=0.0):
    rings = []
    for z in z_levels:
        p = outline(z, inset)
        rings.append(np.column_stack([p, np.full(len(p), z)]))
    return loft(rings)

zl = Z_MAX * (np.linspace(0, 1, 70) ** 1.8)
hull = hull_loft(zl)

# cut above the sheer line (side profile extruded across Y)
xs = np.linspace(-2, L + 2, 200)
sheer_poly = np.vstack([np.column_stack([xs, z_top(xs)]), [[L + 2, 60], [-2, 60]]])
# polygon not convex -> build with CrossSection
cs = m3d.CrossSection([sheer_poly.tolist()])
above = cs.extrude(40.0)          # extrude along +Z, poly in (x, y)
# map (x, y, z) -> (x, z-20, y) : rotation about X by -90deg then translate
above = above.rotate([90, 0, 0]).translate([0, 20, 0])
hull = hull - above

# deck cavity
zc = np.linspace(Z_DECK, Z_MAX + 3, 12)
cav = hull_loft(zc, inset=T_WALL)
xd = np.linspace(-2, L + 2, 200)
deck_poly = np.vstack([np.column_stack([xd, z_deck(xd)]), [[L + 2, 60], [-2, 60]]])
above_deck = m3d.CrossSection([deck_poly.tolist()]).extrude(40.0).rotate([90, 0, 0]).translate([0, 20, 0])
cav = cav ^ above_deck
hull = hull - cav

# hawse holes at the bow
HX, HZ, HR = 50.0, 14.7, 2.0
# outer surface point and plan-view normal of the hull side at (HX, HZ)
_p = outline(HZ)
_port = _p[1:len(_p) // 2 + 1]
_i = np.argmin(np.abs(_port[:, 0] - HX))
_y = np.interp(HX, _port[:, 0], _port[:, 1]) if np.all(np.diff(_port[:, 0]) > 0) else _port[_i, 1]
_d = _port[min(_i + 1, len(_port) - 1)] - _port[max(_i - 1, 0)]
_n = np.array([-_d[1], _d[0]]); _n = _n / np.linalg.norm(_n)
if _n[1] < 0: _n = -_n
ang = np.degrees(np.arctan2(_n[1], _n[0]))          # angle of outward normal from +x
for sgn in (1, -1):
    cyl = prism(circle(0, 0, HR, 40), 'z', -4.0, 4.0)   # axis along z
    cyl = cyl.rotate([0, 90, 0])                       # axis along x
    cyl = cyl.rotate([0, 0, sgn * ang])                # axis along the outward normal
    hull = hull - cyl.translate([HX, sgn * _y, HZ])

# ---------------------------------------------------------------- bridge (cabin)
CX0, CX1, CY = 16.5, 37.0, 10.5
WT = 2.0
Z_ROOF_B, Z_ROOF_T = 30.5, 33.0
cab = prism(rrect(CX0, CX1, -CY, CY, 1.5), 'z', Z_DECK - 0.5, Z_ROOF_B + 0.5)
cab_in = prism(rrect(CX0 + WT, CX1 - WT, -CY + WT, CY - WT, 0.5), 'z', Z_DECK, Z_ROOF_B)
cab = cab - cab_in
# windows
cab = cab - prism(rrect(-5.25, 5.25, 18.5, 28.0, 1.0), 'x', CX1 - 3, CX1 + 1)   # front
cab = cab - prism(rrect(21.5, 32.0, 18.5, 28.0, 1.5), 'y', -CY - 1, CY + 1)     # sides
cab = cab - prism(rrect(-6.0, 6.0, 18.5, 27.5, 1.0), 'x', CX0 - 1, CX0 + 3)     # rear

roof = prism(rrect(14.5, 41.0, -12.0, 12.0, 3.0), 'z', Z_ROOF_B, Z_ROOF_T)

# ---------------------------------------------------------------- chimney
CHX = 21.0
chim = prism(circle(CHX, 0, 3.5, 64), 'z', Z_ROOF_T - 0.5, 48.0)
chim_hole = prism(circle(CHX, 0, 1.5, 48), 'z', 48.0 - 11.0, 49.0)

# ---------------------------------------------------------------- cargo box
box = prism(rrect(3.5, 14.3, -6.0, 6.0, 0.5), 'z', Z_DECK - 0.5, 15.5)
box_in = prism(rrect(5.4, 12.4, -4.0, 4.0, 0.3), 'z', Z_DECK + 1.0, 16.0)
box = box - box_in

boat = hull + cab + roof + chim + box
boat = boat - chim_hole

bb = boat.bounding_box()
boat = boat.translate([-bb[0], 0, -bb[2]])
mesh = boat.to_mesh()
v = np.array(mesh.vert_properties)[:, :3]
f = np.array(mesh.tri_verts)
tm = trimesh.Trimesh(v, f, process=True)
parts = [p for p in tm.split(only_watertight=False) if abs(p.volume) > 1.0]
tm = parts[0] if len(parts) == 1 else trimesh.util.concatenate(parts)
ext = tm.bounds[1] - tm.bounds[0]
tm.apply_scale([60.0 / ext[0], 1.0, 1.0])
tm.export('/home/agent/out/benchy.stl')
print('watertight', tm.is_watertight, 'volume', tm.volume, 'bounds', tm.bounds.tolist(), 'bodies', len(tm.split(only_watertight=False)))
