import math
import time
import numpy as np
import cadquery as cq
from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections
from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing, BRepBuilderAPI_MakeSolid
from OCP.TopoDS import TopoDS
from OCP.ShapeFix import ShapeFix_Solid
from shapely.geometry import Polygon
import trimesh

# =============================================================================
# 3DBenchy Parametric CAD Model (CadQuery / OpenCascade) — V5 (Final Polish)
# Units: mm
# Orientation: +X bow, +Z up, bottom on Z=0, stern-most at X=0, symmetric Y=0
# Official dimensions: 60.00 x 31.00 x 48.00 mm
# =============================================================================

# --- Overall Dimensions ---
TOTAL_LENGTH = 60.00
TOTAL_WIDTH = 31.00
TOTAL_HEIGHT = 48.00

# --- Hull & Rub-Rail Parameters ---
RUB_RAIL_OUT = 0.75       # Outward protrusion of rub-rail beyond main hull
RUB_RAIL_H = 1.35         # Vertical height of rub-rail band
RUB_RAIL_CHAMFER = 0.70   # 45-deg chamfer height below rub-rail
BULWARK_THICK = 1.65      # Inner hull wall thickness below rub-rail

# --- Sheer & Deck Heights ---
Z_SHEER_STERN = 18.00     # Stern gunwale height at X=0 (2.5 mm above cargo box top 15.50)
Z_SHEER_MID = 17.00       # Midship lowest gunwale height
Z_SHEER_BOW = 24.60       # Bow tip gunwale height at X=60 (aligns with front window sill)
Z_DECK_AFT = 11.40        # Flat aft cockpit & cabin floor height

# --- Cargo Box (official: outer 12.00 x 10.81, inner 8.00 x 7.00, top Z=15.50, depth 9.00) ---
BOX_OUTER_W = 12.00
BOX_OUTER_L = 10.81
BOX_INNER_W = 8.00
BOX_INNER_L = 7.00
BOX_TOP_Z = 15.50
BOX_DEPTH = 9.00

# --- Bridge / Cabin Parameters ---
CABIN_REAR_X = 14.50      # Outer rear face of cabin wall (vertical)
CABIN_OUTER_W = 17.60     # Outer width port-to-starboard (uniform 2.20 mm side roof overhang!)
CABIN_WALL_T = 2.10       # Wall thickness
CABIN_FRONT_TILT_DEG = 7.0  # Backward tilt of front cabin wall from vertical

# --- Roof (official: length 23.00 mm, slope 5.5 deg downward toward stern) ---
ROOF_LENGTH = 23.00
ROOF_WIDTH = 22.00        # Overhangs cabin walls by exact 2.20 mm on port & starboard
ROOF_SLOPE_DEG = 5.50
ROOF_REAR_X = 12.30       # Rear edge of roof (overhangs cabin rear by exact 2.20 mm)
ROOF_FRONT_TOP_Z = 39.20  # Top Z at front edge of roof (~37.00 at rear edge)
ROOF_FASCIA_T = 1.30      # Crisp outer roof edge thickness
ROOF_BEVEL_H = 0.80       # Subtle printable chamfer under roof overhang
ROOF_CEILING_T = 2.20     # Roof thickness from top surface to interior ceiling

# --- Side Archway Doorways ---
DOOR_X_REAR = 18.30
DOOR_WIDTH = 10.80        # Semicircular arch radius = 5.40 mm
DOOR_ARCH_TOP_Z = 33.60   # Crown of semicircular arch (crisp ~2.4 mm spandrel under eaves)

# --- Front Window (official: 10.50 wide x 9.50 tall) ---
FRONT_WIN_W = 10.50
FRONT_WIN_H = 9.50
FRONT_WIN_TOP_Z = 34.30

# --- Rear Porthole (official: ID 9.00 mm, OD 12.00 mm) ---
PORTHOLE_ID = 9.00
PORTHOLE_OD = 12.00
PORTHOLE_PROTRUSION = 0.85
PORTHOLE_CENTER_Z = 25.50

# --- Chimney (official: top Z=48.00, OD=7.00, ID=3.00, depth=11.00) ---
CHIMNEY_X = 20.00
CHIMNEY_TOP_Z = 48.00
CHIMNEY_COLLAR_OD = 7.00
CHIMNEY_COLLAR_H = 1.90
CHIMNEY_CHAMFER_H = 0.50
CHIMNEY_SHAFT_OD = 5.80
CHIMNEY_ID = 3.00
CHIMNEY_HOLE_DEPTH = 11.00

# --- Hawsepipe (official: ID 4.00 mm) ---
HAWSE_X = 51.20
HAWSE_Z = 16.50
HAWSE_ID = 4.00
HAWSE_OD = 5.20
HAWSE_PROTRUSION = 0.45

# --- Stern Flagpole / Rod Holder ---
ROD_HOLDER_X = 3.00
ROD_HOLDER_OD = 4.00
ROD_HOLDER_ID = 2.00
ROD_HOLDER_DEPTH = 5.50

# --- Subtle Conformal Stern Nameplate Plaque ---
PLATE_W = 12.50
PLATE_H = 4.00
PLATE_PROTRUSION = 0.28
PLATE_CENTER_Z = 10.50


# =============================================================================
# Hull Curve Functions
# =============================================================================

_SHEER_COEFFS = np.polyfit(
    np.array([0.0, 17.0, 38.0, 60.0]),
    np.array([Z_SHEER_STERN, Z_SHEER_MID, 19.00, Z_SHEER_BOW]),
    3,
)


def z_sheer(x):
    return float(np.polyval(_SHEER_COEFFS, np.clip(x, -3.0, 63.0)))


def z_deck(x):
    """Exterior deck: flat at Z_DECK_AFT aft/midship, curving cleanly up along foredeck over hawsepipe."""
    if x <= 26.0:
        return Z_DECK_AFT
    t = np.clip((x - 26.0) / 32.5, 0.0, 1.0)
    s = 2.0 * t**2 - 1.0 * t**3
    return float(Z_DECK_AFT + (22.30 - Z_DECK_AFT) * s)


def x_bow(z):
    """Bow stem X(z) of main hull (without RUB_RAIL_OUT): full convex tugboat bow."""
    t = z / Z_SHEER_BOW
    # +0.023 compensates discrete waterline spline/tessellation chord so mesh max X == 60.000
    p0, p1 = 41.80, TOTAL_LENGTH - RUB_RAIL_OUT + 0.023
    m0, m1 = 1.15 * Z_SHEER_BOW, 0.22 * Z_SHEER_BOW
    h00 = 2 * t**3 - 3 * t**2 + 1
    h10 = t**3 - 2 * t**2 + t
    h01 = -2 * t**3 + 3 * t**2
    h11 = t**3 - t**2
    return float(h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1)


def x_stern(z):
    """Stern center X(z) of main hull (without RUB_RAIL_OUT), clean ~9.0 deg transom overhang."""
    x_bot = 3.60
    return float(x_bot - ((x_bot - RUB_RAIL_OUT) / Z_SHEER_STERN) * z)


def half_width_scale(z):
    """Main hull max half-width vs Z: sleek round-bilge tugboat cross-section (~38 deg overhang at Z=0)."""
    # +0.017 compensates discrete waterline spline/tessellation chord so mesh Y == +-15.500
    w_max_main = TOTAL_WIDTH / 2.0 - RUB_RAIL_OUT + 0.017
    t = np.clip(z / 17.5, 0.0, 1.0)
    return float(7.80 + (w_max_main - 7.80) * (1.0 - (1.0 - t) ** 1.95))


def build_waterline_points(z, offset=0.0, n_pts=96):
    """
    Generate N uniformly-parameterized 2D points (x, y) CCW around the closed hull waterline
    at height z, with optional 2D normal offset. Strictly Y-symmetric, starting at stern (y=0).
    """
    xs = x_stern(z)
    xb = x_bow(z)
    L = xb - xs
    Wmax = half_width_scale(z)
    stern_ratio = 0.74
    crown = 0.90

    pts_port = []
    y_st = Wmax * stern_ratio
    for i in range(12):
        frac = i / 12.0
        yy = y_st * 0.85 * frac
        xx = xs + crown * (frac ** 2.0)
        pts_port.append((xx, yy))

    n_side = 70
    theta = np.linspace(0.0, math.pi / 2.0, n_side)
    us = 0.035 + 0.965 * np.sin(theta)
    u_peak = 0.48
    for u in us:
        if u >= u_peak:
            s = (u - u_peak) / (1.0 - u_peak)
            y_norm = (max(0.0, 1.0 - s ** 2.04)) ** 0.62
        else:
            s = (u_peak - u) / u_peak
            y_norm = 1.0 - (1.0 - stern_ratio) * (s ** 1.9)
        x = xs + u * L
        y = Wmax * y_norm
        pts_port.append((x, y))

    pts_stbd = [(x, -y) for (x, y) in reversed(pts_port[1:-1])]
    poly = Polygon(pts_port + pts_stbd)

    if abs(offset) > 1e-6:
        poly = poly.buffer(offset, quad_segs=32, join_style=1)

    coords = np.array(poly.exterior.coords[:-1])
    if not poly.exterior.is_ccw:
        coords = coords[::-1]

    d_stern = (coords[:, 0] - coords[:, 0].min()) ** 2 + coords[:, 1] ** 2
    s_idx = int(np.argmin(d_stern))
    coords = np.roll(coords, -s_idx, axis=0)
    b_idx = int(np.argmax(coords[:, 0]))

    half1 = coords[: b_idx + 1]
    half2 = np.vstack([coords[b_idx:], coords[0:1]])[::-1]
    port = half1.copy() if np.mean(half1[:, 1]) >= 0 else half2.copy()

    port[0, 1] = 0.0
    port[-1, 1] = 0.0

    diffs = np.diff(port, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = cum[-1]

    n_half = n_pts // 2
    s_targets = np.linspace(0.0, total_len, n_half + 1)
    px = np.interp(s_targets, cum, port[:, 0])
    py = np.interp(s_targets, cum, port[:, 1])
    py[0] = 0.0
    py[-1] = 0.0

    full_x = np.concatenate([px, px[-2:0:-1]])
    full_y = np.concatenate([py, -py[-2:0:-1]])
    return list(zip(full_x.tolist(), full_y.tolist()))


def make_waterline_wire(pts_2d, z):
    vecs = [cq.Vector(x, y, float(z)) for (x, y) in pts_2d]
    edge = cq.Edge.makeSpline(vecs, periodic=True)
    return cq.Wire.assembleEdges([edge])


def loft_waterlines(z_levels, offset=0.0, n_pts=96):
    wires = [make_waterline_wire(build_waterline_points(z, offset=offset, n_pts=n_pts), z) for z in z_levels]
    return cq.Solid.makeLoft(wires, ruled=False)


def make_closed_ring_solid(wires):
    """Build a closed toroidal solid from a cyclic list of closed 3D wires."""
    sew = BRepBuilderAPI_Sewing(1e-4)
    n = len(wires)
    for i in range(n):
        w_a = wires[i]
        w_b = wires[(i + 1) % n]
        loft = BRepOffsetAPI_ThruSections(False, True)
        loft.AddWire(w_a.wrapped)
        loft.AddWire(w_b.wrapped)
        loft.Build()
        sew.Add(loft.Shape())
    sew.Perform()
    shell = TopoDS.Shell_s(sew.SewedShape())
    mk_solid = BRepBuilderAPI_MakeSolid(shell)
    fixer = ShapeFix_Solid(mk_solid.Solid())
    fixer.Perform()
    fixed = cq.Solid(fixer.Solid())
    if fixed.Volume() < 0:
        fixed = cq.Solid(fixed.wrapped.Reversed())
    return fixed


def make_xz_band_solid(z_low_fn, z_high_fn, x_min=-5.0, x_max=65.0, y_half=25.0, n_x=90):
    xs = np.linspace(x_min, x_max, n_x)
    pts_top = [(float(x), float(z_high_fn(x))) for x in xs]
    pts_bot = [(float(x), float(z_low_fn(x))) for x in reversed(xs)]
    return (
        cq.Workplane("XZ")
        .polyline(pts_top + pts_bot)
        .close()
        .extrude(y_half, both=True)
        .val()
    )


def roof_top_z(x):
    roof_front_x = ROOF_REAR_X + ROOF_LENGTH * math.cos(math.radians(ROOF_SLOPE_DEG))
    slope = math.tan(math.radians(ROOF_SLOPE_DEG))
    return ROOF_FRONT_TOP_Z - (roof_front_x - x) * slope


def build_benchy():
    t0 = time.time()
    print("Building 3DBenchy (V5)...")

    # -------------------------------------------------------------------------
    # 1. Outer Hull + Continuous 45-deg Chamfered Rub-Rail
    # -------------------------------------------------------------------------
    z_levels = [0.0, 1.0, 2.6, 5.0, 8.0, 11.5, 15.0, 18.5, 22.0, 26.0]
    print("  [1/8] Lofting outer hull & rub-rail...")
    hull_raw = loft_waterlines(z_levels, offset=0.0, n_pts=96)
    sheer_clip = make_xz_band_solid(lambda x: -1.0, z_sheer)
    hull_main = hull_raw.intersect(sheer_clip)

    z_grid = np.linspace(13.0, 26.5, 28)
    _grid_cache = {}

    def sheer_3d_wire(dz, offset, n_pts=96):
        if offset not in _grid_cache:
            _grid_cache[offset] = np.array(
                [build_waterline_points(zg, offset=offset, n_pts=n_pts) for zg in z_grid]
            )
        grid_pts = _grid_cache[offset]
        pts0 = grid_pts[10]
        zs = [z_sheer(x) + dz for (x, y) in pts0]
        out_vecs = []
        for i in range(n_pts):
            zi = zs[i]
            for _ in range(4):
                xi = float(np.interp(zi, z_grid, grid_pts[:, i, 0]))
                zi = z_sheer(xi) + dz
            xi = float(np.interp(zi, z_grid, grid_pts[:, i, 0]))
            yi = float(np.interp(zi, z_grid, grid_pts[:, i, 1]))
            out_vecs.append(cq.Vector(xi, yi, zi))
        edge = cq.Edge.makeSpline(out_vecs, periodic=True)
        return cq.Wire.assembleEdges([edge])

    dz_bot = -(RUB_RAIL_H + RUB_RAIL_CHAMFER)
    dz_mid = -RUB_RAIL_H
    dz_top = 0.6

    w0 = sheer_3d_wire(dz_bot, offset=-1.4, n_pts=96)
    w1 = sheer_3d_wire(dz_bot, offset=-0.1, n_pts=96)
    w2 = sheer_3d_wire(dz_mid, offset=RUB_RAIL_OUT, n_pts=96)
    w3 = sheer_3d_wire(dz_top, offset=RUB_RAIL_OUT, n_pts=96)
    w4 = sheer_3d_wire(dz_top, offset=-1.4, n_pts=96)

    rail_ring = make_closed_ring_solid([w0, w1, w2, w3, w4])
    rail_band = rail_ring.intersect(sheer_clip)
    hull_outer_solid = hull_main.fuse(rail_band)

    # -------------------------------------------------------------------------
    # 2. Hollow Out Recessed Deck (Aft Deck, Side Walkways, Curved Foredeck)
    # -------------------------------------------------------------------------
    print("  [2/8] Carving recessed deck...")
    inner_z_levels = [9.0, 11.5, 14.5, 18.0, 21.5, 25.5, 30.0]
    hull_inner_raw = loft_waterlines(inner_z_levels, offset=-BULWARK_THICK, n_pts=96)
    deck_cut_band = make_xz_band_solid(z_deck, lambda x: 33.0)
    deck_cutter = hull_inner_raw.intersect(deck_cut_band)
    hull = hull_outer_solid.cut(deck_cutter)

    # -------------------------------------------------------------------------
    # 3. Stern Cargo Box (official: 12.00 x 10.81 outer, 8.00 x 7.00 inner, Z=15.50, depth 9.00)
    # -------------------------------------------------------------------------
    print("  [3/8] Adding stern cargo box...")
    box_x_front = CABIN_REAR_X + 0.5
    box_x_rear = CABIN_REAR_X - BOX_OUTER_L
    wall_rear_t = (BOX_OUTER_L - BOX_INNER_L) / 2.0
    inner_x_rear = box_x_rear + wall_rear_t
    inner_x_front = inner_x_rear + BOX_INNER_L

    cargo_outer = (
        cq.Workplane("XY")
        .workplane(offset=4.5)
        .center((box_x_rear + box_x_front) / 2.0, 0.0)
        .rect(box_x_front - box_x_rear, BOX_OUTER_W)
        .extrude(BOX_TOP_Z - 4.5)
        .val()
        .intersect(hull_outer_solid)
    )
    cargo_inner = (
        cq.Workplane("XY")
        .workplane(offset=BOX_TOP_Z - BOX_DEPTH)
        .center((inner_x_rear + inner_x_front) / 2.0, 0.0)
        .rect(BOX_INNER_L, BOX_INNER_W)
        .extrude(BOX_DEPTH + 5.0)
        .val()
    )
    hull = hull.fuse(cargo_outer).cut(cargo_inner)

    # -------------------------------------------------------------------------
    # 4. Stern Flagpole / Rod Holder & Subtle Conformal Stern Nameplate
    # -------------------------------------------------------------------------
    print("  [4/8] Adding stern flagpole holder & subtle conformal nameplate...")
    rod_top_z = z_sheer(ROD_HOLDER_X)
    rod_boss = (
        cq.Workplane("XY")
        .workplane(offset=Z_DECK_AFT - 1.0)
        .center(ROD_HOLDER_X, 0.0)
        .circle(ROD_HOLDER_OD / 2.0)
        .extrude(rod_top_z - Z_DECK_AFT + 2.5)
        .val()
        .intersect(hull_outer_solid)
        .cut(cargo_inner)
    )
    rod_hole = (
        cq.Workplane("XY")
        .workplane(offset=rod_top_z - ROD_HOLDER_DEPTH)
        .center(ROD_HOLDER_X, 0.0)
        .circle(ROD_HOLDER_ID / 2.0)
        .extrude(ROD_HOLDER_DEPTH + 3.0)
        .val()
    )
    hull = hull.fuse(rod_boss).cut(rod_hole)

    hull_plate_env = loft_waterlines(
        [7.0, 9.0, 11.0, 13.0, 15.0], offset=PLATE_PROTRUSION, n_pts=96
    )
    plate_box = (
        cq.Workplane("YZ")
        .workplane(offset=-1.0)
        .center(0.0, PLATE_CENTER_Z)
        .rect(PLATE_W, PLATE_H)
        .extrude(6.0)
        .val()
    )
    plaque = plate_box.intersect(hull_plate_env)
    hull = hull.fuse(plaque)

    # -------------------------------------------------------------------------
    # 5. Bow Hawsepipe (official ID 4.00 mm + slim conformal circular bosses)
    # -------------------------------------------------------------------------
    print("  [5/8] Adding bow hawsepipe...")
    hull_hawse_env = loft_waterlines(
        [11.0, 14.0, 16.5, 19.5, 22.5], offset=HAWSE_PROTRUSION, n_pts=96
    )
    hawse_cyl_outer = (
        cq.Workplane("XZ")
        .center(HAWSE_X, HAWSE_Z)
        .circle(HAWSE_OD / 2.0)
        .extrude(20.0, both=True)
        .val()
    )
    hawse_boss = hawse_cyl_outer.intersect(hull_hawse_env).cut(deck_cutter)
    hawse_hole = (
        cq.Workplane("XZ")
        .center(HAWSE_X, HAWSE_Z)
        .circle(HAWSE_ID / 2.0)
        .extrude(22.0, both=True)
        .val()
    )
    hull = hull.fuse(hawse_boss).cut(hawse_hole)

    # -------------------------------------------------------------------------
    # 6. Bridge / Cabin (Slim Walls, Wide Arched Doorways, Front Window, Rear Porthole)
    # -------------------------------------------------------------------------
    print("  [6/8] Building bridge / cabin...")
    roof_front_x = ROOF_REAR_X + ROOF_LENGTH * math.cos(math.radians(ROOF_SLOPE_DEG))
    front_wall_ref_x = roof_front_x - 2.20
    front_wall_ref_z = roof_top_z(front_wall_ref_x) - (ROOF_FASCIA_T + ROOF_BEVEL_H)
    tan_front = math.tan(math.radians(CABIN_FRONT_TILT_DEG))

    def front_wall_x(z):
        return front_wall_ref_x + (front_wall_ref_z - z) * tan_front

    z_cab_bot = 9.0
    cabin_outer_pts = [
        (CABIN_REAR_X, z_cab_bot),
        (front_wall_x(z_cab_bot), z_cab_bot),
        (front_wall_x(41.0), 41.0),
        (CABIN_REAR_X, 41.0),
    ]
    cabin_outer = (
        cq.Workplane("XZ")
        .polyline(cabin_outer_pts)
        .close()
        .extrude(CABIN_OUTER_W / 2.0, both=True)
        .val()
    )
    roof_clip = make_xz_band_solid(lambda x: 0.0, roof_top_z, x_min=5.0, x_max=45.0, y_half=20.0)
    cabin_outer = cabin_outer.intersect(roof_clip)

    # Clean flat interior floor at Z_DECK_AFT inside the entire wheelhouse
    dx_front_wall = CABIN_WALL_T / math.cos(math.radians(CABIN_FRONT_TILT_DEG))
    cabin_inner_pts = [
        (CABIN_REAR_X + CABIN_WALL_T, Z_DECK_AFT),
        (front_wall_x(Z_DECK_AFT) - dx_front_wall, Z_DECK_AFT),
        (front_wall_x(40.5) - dx_front_wall, 40.5),
        (CABIN_REAR_X + CABIN_WALL_T, 40.5),
    ]
    cabin_inner = (
        cq.Workplane("XZ")
        .polyline(cabin_inner_pts)
        .close()
        .extrude(CABIN_OUTER_W / 2.0 - CABIN_WALL_T, both=True)
        .val()
    )
    ceiling_clip = make_xz_band_solid(
        lambda x: Z_DECK_AFT,
        lambda x: roof_top_z(x) - ROOF_CEILING_T,
        x_min=10.0,
        x_max=42.0,
        y_half=15.0,
    )
    cabin_inner = cabin_inner.intersect(ceiling_clip)

    # Also carve the flat cabin floor cleanly out of hull so there's zero ramp inside cabin!
    hull = hull.cut(cabin_inner)
    cabin = cabin_outer.cut(cabin_inner)

    # Side Arched Doorways
    door_r = DOOR_WIDTH / 2.0
    door_cx = DOOR_X_REAR + door_r
    door_arch_cz = DOOR_ARCH_TOP_Z - door_r
    door_cut = (
        cq.Workplane("XZ")
        .moveTo(DOOR_X_REAR, Z_DECK_AFT)
        .lineTo(DOOR_X_REAR + DOOR_WIDTH, Z_DECK_AFT)
        .lineTo(DOOR_X_REAR + DOOR_WIDTH, door_arch_cz)
        .threePointArc((door_cx, DOOR_ARCH_TOP_Z), (DOOR_X_REAR, door_arch_cz))
        .close()
        .extrude(CABIN_OUTER_W / 2.0 + 3.0, both=True)
        .val()
    )
    cabin = cabin.cut(door_cut)

    # Front Rectangular Window (official: 10.50 wide x 9.50 tall)
    win_center_z = FRONT_WIN_TOP_Z - (FRONT_WIN_H / 2.0) * math.cos(math.radians(CABIN_FRONT_TILT_DEG))
    win_center_x = front_wall_x(win_center_z)
    front_win_cut = (
        cq.Workplane("YZ")
        .rect(FRONT_WIN_W, FRONT_WIN_H)
        .extrude(6.0, both=True)
        .rotate((0, 0, 0), (0, 1, 0), -CABIN_FRONT_TILT_DEG)
        .translate((win_center_x, 0.0, win_center_z))
        .val()
    )
    cabin = cabin.cut(front_win_cut)

    # Rear Porthole (official: ID 9.00 mm, OD 12.00 mm raised ring)
    porthole_flange = (
        cq.Workplane("YZ")
        .workplane(offset=CABIN_REAR_X - PORTHOLE_PROTRUSION)
        .center(0.0, PORTHOLE_CENTER_Z)
        .circle(PORTHOLE_OD / 2.0)
        .extrude(PORTHOLE_PROTRUSION + CABIN_WALL_T * 0.6)
        .val()
    )
    porthole_hole = (
        cq.Workplane("YZ")
        .workplane(offset=CABIN_REAR_X - PORTHOLE_PROTRUSION - 2.0)
        .center(0.0, PORTHOLE_CENTER_Z)
        .circle(PORTHOLE_ID / 2.0)
        .extrude(PORTHOLE_PROTRUSION + CABIN_WALL_T + 5.0)
        .val()
    )
    cabin = cabin.fuse(porthole_flange).cut(porthole_hole)

    # -------------------------------------------------------------------------
    # 7. Cabin Roof
    # -------------------------------------------------------------------------
    print("  [7/8] Building cabin roof...")
    roof_mid_x = ROOF_REAR_X + 0.5 * ROOF_LENGTH * math.cos(math.radians(ROOF_SLOPE_DEG))
    roof_mid_z = roof_top_z(roof_mid_x)

    roof_fascia = (
        cq.Workplane("XY")
        .rect(ROOF_LENGTH, ROOF_WIDTH)
        .extrude(-ROOF_FASCIA_T)
    )
    roof_bevel = (
        cq.Workplane("XY")
        .workplane(offset=-ROOF_FASCIA_T)
        .rect(ROOF_LENGTH, ROOF_WIDTH)
        .workplane(offset=-ROOF_BEVEL_H)
        .rect(ROOF_LENGTH - 2.0 * ROOF_BEVEL_H, ROOF_WIDTH - 2.0 * ROOF_BEVEL_H)
        .loft(ruled=True)
    )
    roof_local = roof_fascia.union(roof_bevel)
    roof = (
        roof_local
        .rotate((0, 0, 0), (0, 1, 0), -ROOF_SLOPE_DEG)
        .translate((roof_mid_x, 0.0, roof_mid_z))
        .val()
    )
    roof = roof.cut(cabin_inner)

    # -------------------------------------------------------------------------
    # 8. Chimney
    # -------------------------------------------------------------------------
    print("  [8/8] Building chimney...")
    chimney_base_z = roof_top_z(CHIMNEY_X) - 1.5
    collar_bot_z = CHIMNEY_TOP_Z - CHIMNEY_COLLAR_H
    chamfer_bot_z = collar_bot_z - CHIMNEY_CHAMFER_H

    shaft = (
        cq.Workplane("XY")
        .workplane(offset=chimney_base_z)
        .center(CHIMNEY_X, 0.0)
        .circle(CHIMNEY_SHAFT_OD / 2.0)
        .extrude(chamfer_bot_z - chimney_base_z)
        .val()
    )
    chamfer = (
        cq.Workplane("XY")
        .workplane(offset=chamfer_bot_z)
        .center(CHIMNEY_X, 0.0)
        .circle(CHIMNEY_SHAFT_OD / 2.0)
        .workplane(offset=CHIMNEY_CHAMFER_H)
        .circle(CHIMNEY_COLLAR_OD / 2.0)
        .loft(ruled=True)
        .val()
    )
    collar = (
        cq.Workplane("XY")
        .workplane(offset=collar_bot_z)
        .center(CHIMNEY_X, 0.0)
        .circle(CHIMNEY_COLLAR_OD / 2.0)
        .extrude(CHIMNEY_COLLAR_H)
        .val()
    )
    chimney = shaft.fuse(chamfer).fuse(collar)

    chimney_hole = (
        cq.Workplane("XY")
        .workplane(offset=CHIMNEY_TOP_Z - CHIMNEY_HOLE_DEPTH)
        .center(CHIMNEY_X, 0.0)
        .circle(CHIMNEY_ID / 2.0)
        .extrude(CHIMNEY_HOLE_DEPTH + 2.0)
        .val()
    )

    # -------------------------------------------------------------------------
    # Final Assembly
    # -------------------------------------------------------------------------
    print("  Assembling final watertight solid...")
    boat = hull.fuse(cabin).fuse(roof).fuse(chimney).cut(chimney_hole)
    print(f"  Built in {time.time() - t0:.2f}s")
    return boat


def main():
    boat = build_benchy()
    out_stl = "/home/agent/out/benchy.stl"
    cq.exporters.export(boat, out_stl, tolerance=0.015, angularTolerance=0.05)
    print(f"Exported {out_stl}")

    mesh = trimesh.load(out_stl)
    b = mesh.bounds
    if abs(b[0][0]) > 1e-5 or abs(b[0][2]) > 1e-5:
        mesh.apply_translation([-b[0][0], 0.0, -b[0][2]])
        mesh.export(out_stl)
        mesh = trimesh.load(out_stl)
        b = mesh.bounds

    dims = b[1] - b[0]
    comps = mesh.split(only_watertight=False)
    print(f"Mesh check:")
    print(f"  Watertight: {mesh.is_watertight}")
    print(f"  Winding OK: {mesh.is_winding_consistent}")
    print(f"  Volume:     {mesh.volume:.2f} mm^3 ({mesh.volume/1000.0:.3f} cm^3)")
    print(f"  Faces:      {len(mesh.faces)}, Vertices: {len(mesh.vertices)}")
    print(f"  Components: {len(comps)}")
    print(f"  Bounds X:   [{b[0][0]:.4f}, {b[1][0]:.4f}] (L={dims[0]:.4f} mm)")
    print(f"  Bounds Y:   [{b[0][1]:.4f}, {b[1][1]:.4f}] (W={dims[1]:.4f} mm)")
    print(f"  Bounds Z:   [{b[0][2]:.4f}, {b[1][2]:.4f}] (H={dims[2]:.4f} mm)")


if __name__ == "__main__":
    main()
