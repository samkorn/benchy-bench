#!/usr/bin/env python3
"""
3DBenchy re-creation, modelled from memory.

Pure-python procedural CAD: numpy builds lofted / prismatic solids, manifold3d does
the booleans, shapely does 2D offsets, trimesh writes the STL.

Frame: units mm, +X = bow, +Z = up, hull bottom on Z = 0, stern-most point at X = 0,
centred on Y = 0 (+Y = port).
"""
import sys
import numpy as np
import trimesh
import manifold3d as m3
from manifold3d import Manifold, Mesh
from shapely.geometry import Polygon, Point, LineString

OUT_STL = "/home/agent/out/benchy.stl"

# ----------------------------------------------------------------------------------
# parameters
# ----------------------------------------------------------------------------------
L = 60.0                      # overall length
# gunwale (top-view outline of the hull)
XMG, BG, NG, PG = 26.0, 15.5, 3.0, 2.1     # x of max beam, half beam, stern superellipse exp, bow exp
# flat bottom outline (z = 0)
XB0, XB1, XMB, BB, NB, PB = 5.5, 38.5, 23.0, 10.7, 2.6, 1.8
# sheer line
ZSH0, ZBOW, XSHMIN = 11.6, 18.0, 14.0
# section shape exponents (1 = straight, larger = fuller / rounder bilge)
P_STERN, P_MID, P_BOW = 2.0, 2.0, 1.2
ZDECK = 9.8                   # deck level
TW = 2.2                      # bulwark thickness (horizontal)
K1, K2, MV = 48, 72, 30       # hull grid resolution

# bridge (wheel house)
XR = 22.0                     # rear wall, outer face
XF0 = 42.2                    # front wall outer face at deck level
RAKE = np.tan(np.radians(5.0))
WR0, WF0, WTAPER = 8.2, 7.4, 0.4 / 28.0
TWALL = 1.8
ZFLOOR = 18.2                 # raised floor inside the bridge = door sill
# roof
XCH = 29.2                    # chimney axis
ROOF_X0, ROOF_X1, ROOF_HW = 20.5, 43.5, 9.6
ROOF_T, ROOF_ANG = 2.5, 5.5
ZROOF_UNDER = 36.2            # roof underside on the chimney axis
ZTOP = 48.0

# ----------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------
def mk(V, F):
    man = Manifold(Mesh(vert_properties=np.ascontiguousarray(V, dtype=np.float32),
                        tri_verts=np.ascontiguousarray(F, dtype=np.uint32)))
    if man.status() != m3.Error.NoError:
        raise RuntimeError("bad mesh: %s" % man.status())
    return man


def loft(rings, xf=None):
    """rings: list of (n,3) arrays, CCW seen from +z, stacked upwards; flat end caps."""
    rings = [np.asarray(r, float) for r in rings]
    n, m = len(rings[0]), len(rings)
    V = np.vstack(rings + [rings[0].mean(0)[None, :], rings[-1].mean(0)[None, :]])
    F = []
    for k in range(m - 1):
        a, b = k * n, (k + 1) * n
        for i in range(n):
            j = (i + 1) % n
            F.append((a + i, a + j, b + j))
            F.append((a + i, b + j, b + i))
    c0, c1, t = m * n, m * n + 1, (m - 1) * n
    for i in range(n):
        j = (i + 1) % n
        F.append((c0, j, i))
        F.append((c1, t + i, t + j))
    if xf is not None:
        V = xf(V)
    return mk(V, F)


def ring(poly2d, z):
    p = np.asarray(poly2d, float)
    return np.c_[p, np.broadcast_to(np.asarray(z, float), (len(p),))]


def prism(poly2d, z0, z1, xf=None):
    return loft([ring(poly2d, z0), ring(poly2d, z1)], xf)


def circle(cx, cy, r, n=72):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[cx + r * np.cos(a), cy + r * np.sin(a)]


def rect(x0, x1, y0, y1):
    return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], float)


def box(x0, x1, y0, y1, z0, z1):
    return prism(rect(x0, x1, y0, y1), z0, z1)


# orientation-preserving axis maps for prisms
def along_y(V):        # local (u, v, a) -> world (x=u, y=-a, z=v)
    return np.c_[V[:, 0], -V[:, 2], V[:, 1]]


def along_x(V):        # local (u, v, a) -> world (x=a, y=u, z=v)
    return np.c_[V[:, 2], V[:, 0], V[:, 1]]


def rot_y(deg, shift=(0, 0, 0)):
    th = np.radians(deg)
    c, s = np.cos(th), np.sin(th)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    sh = np.asarray(shift, float)
    return lambda V: V @ R.T + sh


def cyl_z(cx, cy, r, z0, z1, n=72):
    return prism(circle(cx, cy, r, n), z0, z1)


def cyl_y(cx, cz, r, y0, y1, n=72):
    return prism(circle(cx, cz, r, n), -y1, -y0, along_y)


def cyl_x(cy, cz, r, x0, x1, n=72):
    return prism(circle(cy, cz, r, n), x0, x1, along_x)


def _corner(P, i):
    p, a, b = P[i], P[i - 1], P[(i + 1) % len(P)]
    d1 = (a - p) / np.linalg.norm(a - p)
    d2 = (b - p) / np.linalg.norm(b - p)
    ang = np.arccos(np.clip(np.dot(d1, d2), -1, 1))
    bis = (d1 + d2) / np.linalg.norm(d1 + d2)
    return p, d1, d2, ang, bis


def fillet_poly(corners, r, n=8):
    rr = np.broadcast_to(np.asarray(r, float), (len(corners),))
    """round every corner of a CCW convex polygon with radius r (n segments each)."""
    P = np.asarray(corners, float)
    out = []
    for i in range(len(P)):
        p, d1, d2, ang, bis = _corner(P, i)
        r = rr[i]
        tl = r / np.tan(ang / 2)
        t1, t2 = p + d1 * tl, p + d2 * tl
        c = p + bis * (r / np.sin(ang / 2))
        a1 = np.arctan2(t1[1] - c[1], t1[0] - c[0])
        a2 = np.arctan2(t2[1] - c[1], t2[0] - c[0])
        while a2 < a1:
            a2 += 2 * np.pi
        for q in np.linspace(a1, a2, n + 1):
            out.append(c + r * np.array([np.cos(q), np.sin(q)]))
    return np.array(out)


def inset_poly(corners, t):
    P = np.asarray(corners, float)
    return np.array([_corner(P, i)[0] + _corner(P, i)[4] * (t / np.sin(_corner(P, i)[3] / 2))
                     for i in range(len(P))])


# ----------------------------------------------------------------------------------
# hull
# ----------------------------------------------------------------------------------
def sheer(x):
    x = np.asarray(x, float)
    aft = 0.3 * (np.clip(XSHMIN - x, 0, None) / XSHMIN) ** 2
    fwd = (ZBOW - ZSH0) * (np.clip(x - XSHMIN, 0, None) / (L - XSHMIN)) ** 2.0
    return ZSH0 + aft + fwd


def hull_grid():
    th = np.linspace(0.0, np.pi / 2, K1 + 1)
    s = np.linspace(0.0, 1.0, K2 + 1)[1:]
    ct, st = np.clip(np.cos(th), 0, 1), np.sin(th)
    xg = np.r_[XMG - XMG * ct ** (2 / NG), XMG + (L - XMG) * s]
    yg = np.r_[BG * st ** (2 / NG), BG * (1 - s ** PG)]
    xb = np.r_[XMB - (XMB - XB0) * ct ** (2 / NB), XMB + (XB1 - XMB) * s]
    yb = np.r_[BB * st ** (2 / NB), BB * (1 - s ** PB)]
    pe = np.r_[P_STERN + (P_MID - P_STERN) * (th / (np.pi / 2)),
               P_MID + (P_BOW - P_MID) * s]
    zg = sheer(xg)
    v = np.linspace(0.0, 1.0, MV)
    f = 1.0 - (1.0 - v[None, :]) ** pe[:, None]
    X = xb[:, None] + (xg - xb)[:, None] * f
    Y = yb[:, None] + (yg - yb)[:, None] * f
    Z = zg[:, None] * v[None, :]
    return X, Y, Z, xg, yg


def hull_solid(X, Y, Z):
    N, M = X.shape
    R = 2 * N - 2
    V = np.empty((M * R, 3))
    for j in range(M):
        star = np.c_[X[:, j], -Y[:, j], Z[:, j]]
        port = np.c_[X[-2:0:-1, j], Y[-2:0:-1, j], Z[-2:0:-1, j]]
        V[j * R:(j + 1) * R] = np.vstack([star, port])
    F = []
    for j in range(M - 1):
        a, b = j * R, (j + 1) * R
        for r in range(R):
            r2 = (r + 1) % R
            F.append((a + r, a + r2, b + r2))
            F.append((a + r, b + r2, b + r))
    top = (M - 1) * R
    P = lambda i: (R - i) % R
    for i in range(N - 1):
        si, sj, pi, pj = i, i + 1, P(i), P(i + 1)
        for tri in ((si, pj, sj), (si, pi, pj),
                    (top + si, top + sj, top + pj), (top + si, top + pj, top + pi)):
            if len(set(tri)) == 3:
                F.append(tri)
    return mk(V, F)


def inset_half(xh, yh, t, K):
    """inward offset of a symmetric outline given by its y>=0 half (stern -> bow);
    returns K points of the y>=0 half of the offset outline, uniformly spaced."""
    pts = np.r_[np.c_[xh, yh], np.c_[xh[-2:0:-1], -yh[-2:0:-1]]]
    poly = Polygon(pts).buffer(-t, join_style=2, mitre_limit=20.0)
    if poly.geom_type == 'MultiPolygon':
        poly = max(poly.geoms, key=lambda g: g.area)
    rg = poly.exterior
    x0, _, x1, _ = poly.intersection(LineString([(-50, 0), (150, 0)])).bounds
    Lr = rg.length
    d0, d1 = rg.project(Point(x0, 0.0)), rg.project(Point(x1, 0.0))
    span = (d1 - d0) % Lr
    if rg.interpolate((d0 + 0.5 * span) % Lr).y < 0:
        span -= Lr
    out = np.empty((K, 2))
    for k, fr in enumerate(np.linspace(0, 1, K)):
        p = rg.interpolate((d0 + fr * span) % Lr)
        out[k] = (p.x, abs(p.y))
    out[0], out[-1] = (x0, 0.0), (x1, 0.0)
    return out


def full_ring(h, z=None):
    xy = np.vstack([np.c_[h[:, 0], -h[:, 1]], np.c_[h[-2:0:-1, 0], h[-2:0:-1, 1]]])
    zz = sheer(xy[:, 0]) if z is None else np.full(len(xy), float(z))
    return np.c_[xy, zz]


def build_hull():
    X, Y, Z, xg, yg = hull_grid()
    outer = hull_solid(X, Y, Z)
    N = X.shape[0]
    xd = np.array([np.interp(ZDECK, Z[i], X[i]) for i in range(N)])
    yd = np.array([np.interp(ZDECK, Z[i], Y[i]) for i in range(N)])
    yd[0] = yd[-1] = 0.0
    K = 160
    h_deck = inset_half(xd, yd, TW, K)
    h_gun = inset_half(xg, yg, TW, K)
    recess = loft([full_ring(h_deck, ZDECK), full_ring(h_gun), full_ring(h_gun, 30.0)])
    return outer, outer - recess, (xd, yd, h_deck, h_gun)


# ----------------------------------------------------------------------------------
# bridge
# ----------------------------------------------------------------------------------
def cab_quad(z):
    xf = XF0 - (z - ZDECK) * RAKE
    wr = WR0 - (z - ZDECK) * WTAPER
    wf = WF0 - (z - ZDECK) * WTAPER
    return np.array([(XR, -wr), (xf, -wf), (xf, wf), (XR, wr)])


def build_bridge():
    z0, z1 = ZDECK - 0.6, 42.0
    outer = loft([ring(fillet_poly(cab_quad(z), (2.0, 3.0, 3.0, 2.0)), z) for z in (z0, z1)])
    inner = lambda z: fillet_poly(inset_poly(cab_quad(z), TWALL), (0.4, 1.2, 1.2, 0.4))
    cavity = loft([ring(inner(z), z) for z in (ZFLOOR, z1)])

    # front window 10.5 x 9.5
    fw = prism(fillet_poly(rect(-5.25, 5.25, 26.2, 35.7), 0.8, 4), 33.0, 47.0, along_x)
    # side doorways (arched top), cut through both walls
    dx0, dx1, zs, rise = 26.4, 36.4, 32.4, 2.2
    hw = (dx1 - dx0) / 2
    Ra = (hw ** 2 + rise ** 2) / (2 * rise)
    zc = zs + rise - Ra
    a0 = np.arctan2(zs - zc, hw)
    arc = [((dx0 + dx1) / 2 + Ra * np.cos(a), zc + Ra * np.sin(a)) for a in np.linspace(a0, np.pi - a0, 25)]
    door_prof = np.array([(dx0, ZFLOOR), (dx1, ZFLOOR)] + arc)
    doors = prism(door_prof, -12.0, 12.0, along_y)
    # rear round window: 9 mm hole, 12 mm flange standing 0.3 proud
    ZRW = 29.2
    rw = cyl_x(0.0, ZRW, 4.5, 19.0, 25.0)
    flange = cyl_x(0.0, ZRW, 6.0, XR - 0.3, XR + 0.5)

    cab = (outer + flange) - (cavity + fw + doors + rw)

    # steering wheel on the inside of the front wall
    zw = 22.5
    xwall = XF0 - (zw - ZDECK) * RAKE - TWALL          # inner face of the front wall
    xa, xb = xwall - 3.0, xwall - 2.1
    wheel = (cyl_x(0.0, zw, 2.8, xa, xb, 48) - cyl_x(0.0, zw, 2.0, xa - 1, xb + 1, 48)
             + box(xa, xb, -2.4, 2.4, zw - 0.4, zw + 0.4) + box(xa, xb, -0.4, 0.4, zw - 2.4, zw + 2.4)
             + cyl_x(0.0, zw, 0.9, xa, xwall + 0.7, 24))
    cab = cab + wheel

    # roof: inclined slab, front edge high
    xf_roof = rot_y(-ROOF_ANG, (XCH, 0.0, ZROOF_UNDER))
    above = prism(rect(-60, 60, -40, 40), 0.2, 60.0, xf_roof)
    cab = cab - above
    roof_outline = fillet_poly(rect(ROOF_X0 - XCH, ROOF_X1 - XCH, -ROOF_HW, ROOF_HW), 2.5)
    roof_top = fillet_poly(rect(ROOF_X0 - XCH + 0.5, ROOF_X1 - XCH - 0.5, -ROOF_HW + 0.5, ROOF_HW - 0.5), 2.0)
    roof = loft([ring(roof_outline, 0.0), ring(roof_outline, ROOF_T - 0.5), ring(roof_top, ROOF_T)], xf_roof)
    chimney = cyl_z(XCH, 0.0, 3.5, 37.0, ZTOP)
    ch_hole = cyl_z(XCH, 0.0, 1.5, ZTOP - 11.0, ZTOP + 1.0)
    return (cab + roof + chimney) - ch_hole


# ----------------------------------------------------------------------------------
# assembly
# ----------------------------------------------------------------------------------
def build():
    outer, hull, info = build_hull()
    bridge = build_bridge()

    # cargo box: 12 x 10.81 outside, 8 x 7 x 9 deep inside, top at z = 15.5
    bx0 = 8.2
    box_o = box(bx0, bx0 + 10.81, -6.0, 6.0, 6.0, 15.5)
    box_i = box(bx0 + 1.905, bx0 + 1.905 + 7.0, -4.0, 4.0, 6.5, 16.5)

    # fishing-rod holder: small slanted tube on the aft deck
    xf_rod = rot_y(-25.0, (6.6, -6.0, ZDECK - 1.2))
    rod_o = prism(circle(0, 0, 1.6, 40), 0.0, 6.0, xf_rod)
    rod_i = prism(circle(0, 0, 0.8, 24), 2.0, 7.0, xf_rod)

    model = hull + bridge + box_o + rod_o
    model = model - (box_i + rod_i)

    # hawse pipes: 4 mm holes through the bow bulwark with a thin flange
    xh, zh = 47.0, 11.9
    cyl = cyl_y(xh, zh, 2.6, -20.0, 20.0)
    pad_p = (cyl ^ outer.translate((0, 0.35, 0)) ^ box(30, 70, 1.0, 30, 0, 30)) - outer.translate((0, -0.3, 0))
    pad_s = (cyl ^ outer.translate((0, -0.35, 0)) ^ box(30, 70, -30, -1.0, 0, 30)) - outer.translate((0, 0.3, 0))
    model = model + pad_p + pad_s
    model = model - cyl_y(xh, zh, 2.0, -20.0, 20.0)
    return model, dict(outer=outer, hull=hull, bridge=bridge, info=info)


def _coarse_ok(chk):
    """still watertight when vertices are welded with a coarse (1e-4 mm) tolerance?"""
    uv, inv = np.unique(np.round(chk.vertices, 4), axis=0, return_inverse=True)
    f = inv.reshape(-1)[chk.faces]
    ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    return trimesh.Trimesh(uv, f[ok], process=False).is_watertight


def export(model):
    """write the STL and verify it by reading it back; if the boolean kernel left
    coincident vertices / zero-area slivers, clean them with increasing tolerance."""
    chk, tol = None, None
    for tol in (1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2):
        mm = model.simplify(tol)
        mesh = mm.to_mesh()
        tm = trimesh.Trimesh(vertices=np.asarray(mesh.vert_properties)[:, :3],
                             faces=np.asarray(mesh.tri_verts), process=True)
        tm.export(OUT_STL)
        chk = trimesh.load(OUT_STL)
        ndeg = int((chk.area_faces < 1e-10).sum())
        if (chk.is_watertight and chk.is_winding_consistent and chk.volume > 0 and ndeg == 0
                and _coarse_ok(chk)):
            break
    return chk, tol, mm


def main():
    model, parts = build()
    chk, tol, mm = export(model)
    print("simplify tol:", tol, " components:", len(mm.decompose()), " watertight:", chk.is_watertight,
          " winding ok:", chk.is_winding_consistent, " degenerate faces:", int((chk.area_faces < 1e-10).sum()))
    print("verts %d faces %d" % (len(chk.vertices), len(chk.faces)))
    print("bounds:\n", np.round(chk.bounds, 3))
    print("volume: stl %.1f  total %.1f  hull_outer %.1f  hull %.1f  bridge %.1f" %
          (chk.volume, model.volume(), parts['outer'].volume(), parts['hull'].volume(), parts['bridge'].volume()))
    return model, parts


if __name__ == "__main__":
    main()
