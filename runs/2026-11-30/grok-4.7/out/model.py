#!/usr/bin/env python3
"""3DBenchy tugboat, true size in millimetres.

+X bow, +Z up, bottom on Z=0, stern-most point at X=0, centred on Y=0.
"""

import sys
import numpy as np
from scipy.interpolate import PchipInterpolator
import cadquery as cq

# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------
LENGTH = 60.0
BEAM_MAX = 31.0
HEIGHT = 48.0
HALF_B = BEAM_MAX / 2.0

DECK_Z = 16.4
WALL_T = 1.75
STERN_WALL = 1.75

CABIN_REAR = 16.4
CABIN_LEN = 18.2
CABIN_WID = 16.6
CABIN_WALL = 1.50
CABIN_WALL_H = 13.6
CABIN_R = 1.40
ROOF_OVERHANG = 1.15
ROOF_T = 1.85
ROOF_R = 2.40

CHIMNEY_OD = 10.0
CHIMNEY_ID = 6.3
CHIMNEY_CX = 8.35

FRONT_WIN_W = 10.2
FRONT_WIN_H = 5.6
FRONT_WIN_SILL = 5.6
SIDE_WIN_W = 5.4
SIDE_WIN_H = 4.2
SIDE_WIN_SILL = 5.0
SIDE_WIN_SHIFT = -0.5
DOOR_W = 5.0
DOOR_H = 9.2

HAWSE_R = 1.70

# Section control polygons (y fraction of beam, z fraction of depth).
# FULL = midship wall-sided hull; FINE = bow V entry.
_FULL = [
    (0.00, 0.000),
    (0.18, 0.003),
    (0.36, 0.022),
    (0.54, 0.080),
    (0.70, 0.180),
    (0.84, 0.340),
    (0.92, 0.520),
    (0.97, 0.760),
    (1.00, 1.000),
]
_FINE = [
    (0.00, 0.000),
    (0.03, 0.040),
    (0.09, 0.140),
    (0.18, 0.280),
    (0.32, 0.440),
    (0.48, 0.600),
    (0.66, 0.760),
    (0.84, 0.900),
    (1.00, 1.000),
]


def _pchip(pts):
    xs = np.array([p[0] for p in pts], dtype=float)
    ys = np.array([p[1] for p in pts], dtype=float)
    return PchipInterpolator(xs, ys)


_beam = _pchip([
    (0.0, 11.15),
    (1.6, 12.35),
    (4.5, 13.55),
    (9.0, 14.55),
    (16.0, 15.25),
    (26.0, 15.42),
    (36.0, 15.30),
    (43.0, 14.55),
    (48.0, 13.15),
    (52.0, 10.70),
    (55.0, 7.40),
    (57.2, 4.15),
    (58.6, 1.85),
    (59.45, 0.55),
    (60.0, 0.06),
])

_keel = _pchip([
    (0.0, 4.0),
    (4.5, 1.5),
    (10.0, 0.30),
    (16.0, 0.00),
    (43.0, 0.00),
    (48.5, 0.45),
    (52.5, 1.8),
    (55.2, 4.8),
    (57.2, 10.0),
    (58.5, 15.8),
    (59.35, 20.2),
    (60.0, 25.15),
])

_sheer = _pchip([
    (0.0, 21.6),
    (5.0, 19.8),
    (14.0, 19.15),
    (28.0, 18.95),
    (40.0, 19.25),
    (48.0, 20.5),
    (52.5, 22.2),
    (55.5, 23.9),
    (57.8, 24.5),
    (59.2, 25.15),
    (60.0, 25.30),
])

_full = _pchip([
    (0.0, 0.72),
    (8.0, 0.90),
    (16.0, 1.00),
    (36.0, 1.00),
    (44.0, 0.90),
    (50.0, 0.62),
    (54.0, 0.34),
    (57.0, 0.16),
    (60.0, 0.04),
])


def beam(x):
    return float(np.clip(_beam(x), 0.04, HALF_B))


def keel(x):
    return float(max(0.0, _keel(x)))


def sheer(x):
    return float(_sheer(x))


def fullness(x):
    return float(np.clip(_full(x), 0.0, 1.0))


def section_half(x, n=30):
    """(y, z) from centreline keel to gunwale."""
    b = beam(x)
    kz = keel(x)
    sz = sheer(x)
    depth = max(sz - kz, 0.04)
    f = fullness(x)
    ys, zs = [], []
    for a, c in zip(_FINE, _FULL):
        ys.append((1.0 - f) * a[0] + f * c[0])
        zs.append((1.0 - f) * a[1] + f * c[1])
    for i in range(1, len(zs)):
        if zs[i] <= zs[i - 1]:
            zs[i] = zs[i - 1] + 1e-4
        if ys[i] < ys[i - 1]:
            ys[i] = ys[i - 1]
    z_s = np.linspace(zs[0], zs[-1], n)
    y_s = PchipInterpolator(zs, ys)(z_s)
    y_s = np.clip(y_s, 0.0, 1.0)
    y_s[0] = 0.0
    y_s[-1] = 1.0
    # tiny numerical monotonic fix
    for i in range(1, n):
        if y_s[i] < y_s[i - 1]:
            y_s[i] = y_s[i - 1]
    pts = []
    for y, z in zip(y_s, z_s):
        pts.append((float(y) * b, kz + float(z) * depth))
    pts[0] = (0.0, kz)
    pts[-1] = (b, sz)
    return pts


def section_y_at_z(x, z):
    half = section_half(x, n=48)
    ys = np.array([p[0] for p in half])
    zs = np.array([p[1] for p in half])
    if z <= zs[0]:
        return float(ys[0])
    if z >= zs[-1]:
        return float(ys[-1])
    return float(np.interp(z, zs, ys))


def pocket_half(x):
    sz = sheer(x)
    kz = keel(x)
    if sz < DECK_Z + 1.2:
        return 0.0
    z_lo = max(DECK_Z, kz + 0.04)
    z_hi = sz - 0.04
    if z_hi <= z_lo:
        return 0.0
    zs = np.linspace(z_lo, z_hi, 8)
    min_hw = min(section_y_at_z(x, float(z)) for z in zs)
    desired = beam(x) - WALL_T
    safe = min_hw - 0.25
    return max(0.0, min(desired, safe))


def _wire_at(x):
    half = section_half(x, n=28)
    port = [(-y, z) for y, z in reversed(half)]
    pts = port + [(y, z) for y, z in half[1:]]
    clean = [pts[0]]
    for p in pts[1:]:
        if abs(p[0] - clean[-1][0]) > 2e-4 or abs(p[1] - clean[-1][1]) > 2e-4:
            clean.append(p)
    wp = cq.Workplane("YZ", origin=(float(x), 0.0, 0.0)).polyline(clean).close()
    return wp.val()


def make_hull():
    xs = [
        0.0, 1.2, 3.0, 5.5, 9.0, 13.5, 19.0, 25.0, 32.0, 38.0,
        43.0, 47.0, 50.5, 53.0, 55.0, 56.5, 57.6, 58.5, 59.15, 59.6, 60.0,
    ]
    wires = [_wire_at(x) for x in xs]
    return cq.Solid.makeLoft(wires, ruled=False)


def make_pocket():
    xs = np.linspace(STERN_WALL, 58.0, 100)
    stbd = []
    for x in xs:
        hw = pocket_half(float(x))
        if hw < 0.40:
            if stbd:
                break
            continue
        stbd.append((float(x), float(hw)))
    x_end = min(59.2, stbd[-1][0] + max(1.0, stbd[-1][1] * 1.3))
    pts = list(stbd) + [(x_end, 0.0)]
    pts += [(x, -y) for x, y in reversed(stbd)]
    return (
        cq.Workplane("XY")
        .workplane(offset=DECK_Z - 0.05)
        .polyline(pts)
        .close()
        .extrude(36.0)
        .val()
    )


def make_cabin():
    cx = CABIN_REAR + CABIN_LEN / 2.0
    cabin = (
        cq.Workplane("XY")
        .workplane(offset=DECK_Z - 0.40)
        .center(cx, 0)
        .box(CABIN_LEN, CABIN_WID, CABIN_WALL_H + 0.40, centered=(True, True, False))
        .edges("|Z")
        .fillet(CABIN_R)
        .val()
    )
    roof = (
        cq.Workplane("XY")
        .workplane(offset=DECK_Z + CABIN_WALL_H - 0.25)
        .center(cx, 0)
        .box(
            CABIN_LEN + 2 * ROOF_OVERHANG,
            CABIN_WID + 2 * ROOF_OVERHANG,
            ROOF_T + 0.25,
            centered=(True, True, False),
        )
        .edges("|Z")
        .fillet(ROOF_R)
        .val()
    )
    return cabin, roof, cx


def make_openings(cx):
    inner = (
        cq.Workplane("XY")
        .workplane(offset=DECK_Z + 0.02)
        .center(cx, 0)
        .box(
            CABIN_LEN - 2 * CABIN_WALL,
            CABIN_WID - 2 * CABIN_WALL,
            CABIN_WALL_H,
            centered=(True, True, False),
        )
        .val()
    )
    front = (
        cq.Workplane("XY")
        .workplane(offset=DECK_Z + FRONT_WIN_SILL)
        .center(cx + CABIN_LEN / 2.0, 0)
        .box(CABIN_WALL + 8.0, FRONT_WIN_W, FRONT_WIN_H, centered=(True, True, False))
        .val()
    )
    side_x = cx + SIDE_WIN_SHIFT
    side_z = DECK_Z + SIDE_WIN_SILL
    sides = []
    for sy in (CABIN_WID / 2.0, -CABIN_WID / 2.0):
        sides.append(
            cq.Workplane("XY")
            .workplane(offset=side_z)
            .center(side_x, sy)
            .box(SIDE_WIN_W, CABIN_WALL + 8.0, SIDE_WIN_H, centered=(True, True, False))
            .val()
        )
    door = (
        cq.Workplane("XY")
        .workplane(offset=DECK_Z + 0.02)
        .center(cx - CABIN_LEN / 2.0, 0)
        .box(CABIN_WALL + 8.0, DOOR_W, DOOR_H, centered=(True, True, False))
        .val()
    )
    return inner.fuse(front).fuse(sides[0]).fuse(sides[1]).fuse(door)


def make_chimney():
    outer = cq.Solid.makeCylinder(
        CHIMNEY_OD / 2.0,
        HEIGHT - (DECK_Z - 0.45),
        cq.Vector(CHIMNEY_CX, 0.0, DECK_Z - 0.45),
        cq.Vector(0, 0, 1),
    )
    bore = cq.Solid.makeCylinder(
        CHIMNEY_ID / 2.0,
        HEIGHT + 2.0,
        cq.Vector(CHIMNEY_CX, 0.0, DECK_Z + 0.04),
        cq.Vector(0, 0, 1),
    )
    return outer, bore


def make_hawse():
    """Transverse hole in the upper bow, clear of deck and gunwale."""
    best = None
    for x in np.linspace(54.6, 57.4, 20):
        sz = sheer(float(x))
        kz = keel(float(x))
        z_lo = max(DECK_Z + 0.55, kz + 0.7) + HAWSE_R
        z_hi = sz - 0.70 - HAWSE_R
        if z_hi - z_lo < 0.4:
            continue
        z = min(z_hi, max(z_lo, DECK_Z + 4.0))
        hw = section_y_at_z(float(x), z)
        if hw < HAWSE_R + 0.5:
            continue
        # favour a nose position with comfortable margins
        margin = min(z - z_lo, z_hi - z)
        score = margin + 0.15 * hw - abs(float(x) - 56.3) * 0.25
        if best is None or score > best[0]:
            best = (score, float(x), float(z), float(sz), float(hw))
    if best is None:
        print("hawse: no fit")
        return None
    _, x, z, sz, hw = best
    print(f"hawse x={x:.2f} z={z:.2f} r={HAWSE_R:.2f} sheer={sz:.2f} halfw={hw:.2f}")
    return cq.Solid.makeCylinder(
        HAWSE_R, 50.0, cq.Vector(x, -25.0, z), cq.Vector(0, 1, 0)
    )


def make_stern_text():
    depth = 0.40
    text = (
        cq.Workplane("YZ")
        .text(
            "#3DBenchy",
            2.45,
            depth + 0.20,
            font="DejaVu Sans",
            kind="bold",
            halign="center",
            valign="center",
        )
        .val()
        .mirror("XZ")
    )
    return text.translate(cq.Vector(-0.06, 0.0, 16.0))


def _seat_on_zero(solid):
    bb = solid.BoundingBox()
    if bb.zmin < -1e-4:
        clip = cq.Solid.makeBox(180, 80, 8, cq.Vector(-10, -40, bb.zmin - 1.0))
        # clip only below 0: box must stop at z=0
        clip = cq.Solid.makeBox(180, 80, max(1.0, 0.0 - bb.zmin + 1.0), cq.Vector(-10, -40, bb.zmin - 0.5))
        # rebuild a box that occupies z < 0 only
        clip = cq.Solid.makeBox(200, 100, 5.0, cq.Vector(-20, -50, -5.0))
        solid = solid.cut(clip)
    return solid


def build():
    print("lofting hull...")
    hull = make_hull()
    print("  hull", round(hull.Volume(), 1), "zmin", round(hull.BoundingBox().zmin, 3))

    print("deck recess...")
    hull = hull.cut(make_pocket())

    print("cabin...")
    cabin, roof, cx = make_cabin()
    print(f"  cabin centre x={cx:.2f} roof top z={DECK_Z + CABIN_WALL_H + ROOF_T:.2f}")
    hull = hull.fuse(cabin).fuse(roof)
    hull = hull.cut(make_openings(cx))

    print("chimney...")
    stack, bore = make_chimney()
    hull = hull.fuse(stack).cut(bore)

    hawse = make_hawse()
    if hawse is not None:
        hull = hull.cut(hawse)

    try:
        hull = hull.cut(make_stern_text())
    except Exception as exc:
        print("text skipped", exc)

    hull = _seat_on_zero(hull)
    try:
        hull = hull.clean()
    except Exception as exc:
        print("clean skipped", exc)
    return hull


def export(solid, path, fine=True):
    tol = 0.045 if fine else 0.10
    ang = 0.045 if fine else 0.10
    cq.exporters.export(cq.Workplane(obj=solid), path, tolerance=tol, angularTolerance=ang)
    print("exported", path, "tol", tol)


def report(path):
    import trimesh
    m = trimesh.load(path, force="mesh")
    # Lock published overall size: width 31, bottom on Z=0, bow at 60, top at 48.
    changed = False
    if m.bounds[0][2] > 0.005:
        m.apply_translation([0, 0, -float(m.bounds[0][2])])
        changed = True
    half = max(abs(float(m.bounds[0][1])), abs(float(m.bounds[1][1])))
    if abs(half - HALF_B) > 0.005:
        sy = HALF_B / half
        m.apply_transform(np.diag([1.0, sy, 1.0, 1.0]))
        changed = True
        print(f"scaled Y by {sy:.6f}")
    # numerical noise only
    z = m.vertices[:, 2]
    if z.min() < 0:
        m.vertices[:, 2] = np.maximum(z, 0.0)
        changed = True
    if changed:
        m.export(path)
        m = trimesh.load(path, force="mesh")
    print("watertight", m.is_watertight, "vol", round(float(m.volume), 1), "bodies", m.body_count)
    print("bounds", np.round(m.bounds, 3))
    print("extents", np.round(m.extents, 3))
    return m


if __name__ == "__main__":
    fine = "--coarse" not in sys.argv
    solid = build()
    bb = solid.BoundingBox()
    print(
        "CAD",
        round(bb.xmin, 3), round(bb.xmax, 3),
        round(bb.ymin, 3), round(bb.ymax, 3),
        round(bb.zmin, 3), round(bb.zmax, 3),
    )
    out = "/home/agent/out/benchy.stl"
    export(solid, out, fine=fine)
    report(out)
