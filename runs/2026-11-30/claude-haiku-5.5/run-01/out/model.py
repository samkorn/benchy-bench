#!/usr/bin/env python3
"""3DBenchy re-creation, built from memory.

Units: mm, real size.  +X = bow, +Z = up, keel/hull bottom on Z=0,
stern transom at X=0, centred on Y=0.

Construction
  * hull      : lofted superellipse cross-sections along X (keel -> deck),
                plan outline / sheer / keel set by PCHIP control curves
  * cabin     : hollow box (1.2 mm walls) with through windows, roof slab
  * chimney   : tube with open top, sits on the aft deck just aft of the cabin
  * railings  : small posts + top rails along bow and stern deck edges
All solids are combined with manifold3d (robust booleans) and exported as
one watertight STL.
"""
import sys
import numpy as np
import trimesh
from scipy.interpolate import PchipInterpolator
from manifold3d import Manifold, Mesh

OUT_STL = "/home/agent/out/benchy.stl"
L = 60.0                      # overall length (X)

# ---------------- hull control curves ----------------
# half-width of the deck (sheer) line versus X
HULL_W = np.array([
    [0.0, 11.5], [2.0, 13.0], [6.0, 14.6], [12.0, 15.4], [20.0, 15.5],
    [30.0, 15.2], [38.0, 14.5], [44.0, 13.2], [49.0, 11.6], [53.0, 9.6],
    [56.0, 7.4], [58.5, 4.5], [60.0, 0.25]])
# deck (sheer) height versus X
HULL_ZD = np.array([[0.0, 19.5], [20.0, 20.0], [40.0, 21.0],
                    [50.0, 22.5], [56.0, 24.0], [60.0, 25.5]])
# keel / bottom height versus X
HULL_ZB = np.array([[0.0, 3.0], [3.0, 0.6], [6.0, 0.0], [42.0, 0.0],
                    [48.0, 1.0], [52.0, 3.5], [56.0, 7.5], [58.0, 10.5],
                    [60.0, 13.5]])
SUPER_N = 2.8                 # cross-section superellipse exponent

# ---------------- cabin / chimney ----------------
CAB_X0, CAB_X1 = 24.5, 41.0
CAB_Y = 9.0
CAB_Z0, CAB_Z1 = 17.0, 33.0
WALL = 1.2
ROOF_T = 1.6
ROOF_OVH = 0.9
CH_X, CH_R = 18.5, 4.4
CH_TOP = 48.0
CH_BORE_R, CH_BORE_Z = 3.3, 44.0


def pchip(ctrl):
    return PchipInterpolator(ctrl[:, 0], ctrl[:, 1], extrapolate=True)


def mani_from_mesh(V, F):
    m = Mesh(vert_properties=np.asarray(V, dtype=np.float32),
             tri_verts=np.asarray(F, dtype=np.uint32))
    return Manifold(m)


def box(x0, x1, y0, y1, z0, z1):
    return Manifold.cube([x1 - x0, y1 - y0, z1 - z0], center=False).translate([x0, y0, z0])


def cyl(xc, yc, z0, z1, r, n=96):
    return Manifold.cylinder(z1 - z0, r, r, n, center=False).translate([xc, yc, z0])


def convex_manifold(pts):
    """Manifold of the convex hull of a point set (outward-oriented faces)."""
    from scipy.spatial import ConvexHull
    hull = ConvexHull(pts)
    V = hull.points
    F = hull.simplices.copy()
    c = V.mean(axis=0)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    cen = V[F].mean(axis=1)
    flip = np.einsum('ij,ij->i', n, cen - c) < 0
    F[flip] = F[flip][:, ::-1]
    return mani_from_mesh(V, F)


def beam(p1, p2, hw=0.4):
    """Convex bar of square section (side 2*hw) between two points."""
    p1 = np.asarray(p1, float)
    p2 = np.asarray(p2, float)
    d = p2 - p1
    d /= np.linalg.norm(d)
    helper = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(d, helper)
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    pts = []
    for p in (p1, p2):
        for su in (-hw, hw):
            for sv in (-hw, hw):
                pts.append(p + su * u + sv * v)
    return convex_manifold(np.array(pts))


def hull_manifold(S=161, M=41):
    fw, fd, fb = pchip(HULL_W), pchip(HULL_ZD), pchip(HULL_ZB)
    u = np.linspace(0.0, 1.0, S)
    xs = L * (0.5 - 0.5 * np.cos(np.pi * u))          # denser at both ends
    th = np.linspace(0.0, np.pi, M)                   # starboard deck -> keel -> port deck
    e = 2.0 / SUPER_N
    py = np.sign(np.cos(th)) * np.abs(np.cos(th)) ** e
    pz = np.sin(th) ** e                              # 0 at deck, 1 at keel
    V = np.zeros((S, M, 3))
    for i, x in enumerate(xs):
        a = float(fw(x))
        zd = float(fd(x))
        zb = float(fb(x))
        V[i, :, 0] = x
        V[i, :, 1] = a * py
        V[i, :, 2] = zd - (zd - zb) * pz
    idx = lambda i, j: i * M + j
    F = []
    for i in range(S - 1):
        for j in range(M):
            j2 = (j + 1) % M
            a0, b0, c0, d0 = idx(i, j), idx(i, j2), idx(i + 1, j2), idx(i + 1, j)
            F.append((a0, c0, b0))
            F.append((a0, d0, c0))
    for j in range(1, M - 1):                          # fan caps (convex profile)
        F.append((idx(0, 0), idx(0, j), idx(0, j + 1)))
        F.append((idx(S - 1, 0), idx(S - 1, j + 1), idx(S - 1, j)))
    F = np.array(F)
    Vf = V.reshape(-1, 3)
    vol = np.einsum('ij,ij->i', Vf[F[:, 0]], np.cross(Vf[F[:, 1]], Vf[F[:, 2]])).sum() / 6.0
    if vol < 0:
        F = F[:, ::-1]
    return mani_from_mesh(Vf, F)


def build():
    fw, fd = pchip(HULL_W), pchip(HULL_ZD)
    hull = hull_manifold()

    # ---- cabin (hollow, through windows) ----
    cab = box(CAB_X0, CAB_X1, -CAB_Y, CAB_Y, CAB_Z0, CAB_Z1)
    cav = box(CAB_X0 + WALL, CAB_X1 - WALL, -CAB_Y + WALL, CAB_Y - WALL, 10.0, CAB_Z1 - WALL)
    cab = cab - cav
    wz0, wz1 = 24.5, 28.0
    for (xa, xb) in [(27.0, 30.0), (33.5, 36.5)]:               # side windows, both walls
        cab = cab - box(xa, xb, -CAB_Y - 1, CAB_Y + 1, wz0, wz1)
    for yc in (-5.0, 0.0, 5.0):                                  # front windows
        cab = cab - box(CAB_X1 - 1.5, CAB_X1 + 1, yc - 1.4, yc + 1.4, wz0, wz1)
    roof = box(CAB_X0 - ROOF_OVH, CAB_X1 + ROOF_OVH, -CAB_Y - 0.8, CAB_Y + 0.8,
               CAB_Z1 - 0.2, CAB_Z1 + ROOF_T)

    # ---- chimney (open top) ----
    zb_ch = float(fd(CH_X)) - 3.0
    chim = cyl(CH_X, 0.0, zb_ch, CH_TOP, CH_R)
    chim = chim - cyl(CH_X, 0.0, CH_BORE_Z, CH_TOP + 1, CH_BORE_R)

    # ---- railings: posts + top rail, both sides, bow and stern ----
    fwv = fw
    parts = []
    for side in (-1.0, 1.0):
        for (xa, xb) in [(1.0, 19.0), (43.0, 58.0)]:
            xs = np.linspace(xa, xb, int(round((xb - xa) / 3.0)) + 1)
            ys = [side * (float(fwv(x)) - 0.5) for x in xs]
            zs = [float(fd(x)) for x in xs]
            for x, y, z in zip(xs, ys, zs):
                parts.append(beam((x, y, z - 1.0), (x, y, z + 3.0), hw=0.4))
            for k in range(len(xs) - 1):
                parts.append(beam((xs[k], ys[k], zs[k] + 2.6),
                                  (xs[k + 1], ys[k + 1], zs[k + 1] + 2.6), hw=0.4))

    result = hull + cab + roof + chim
    for p in parts:
        result = result + p
    return result


def main():
    res = build()
    mesh = res.to_mesh()
    tm = trimesh.Trimesh(vertices=mesh.vert_properties[:, :3].astype(np.float64),
                         faces=mesh.tri_verts.astype(np.int64), process=True)
    tm.export(OUT_STL)
    print("bbox min", tm.bounds[0].round(2), "max", tm.bounds[1].round(2))
    print("size", (tm.bounds[1] - tm.bounds[0]).round(2))
    print("volume_mm3", round(tm.volume, 1), "watertight", tm.is_watertight,
          "winding_ok", tm.is_winding_consistent, "faces", len(tm.faces))


if __name__ == "__main__":
    main()
