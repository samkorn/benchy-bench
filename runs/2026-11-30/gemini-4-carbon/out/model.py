#!/usr/bin/env python3
"""
Parametric CAD model of the #3DBenchy benchmark tugboat.
Generates /home/agent/out/benchy.stl as a single watertight solid in millimetres.

Orientation & Bounds:
  +X = bow (X in [0.0, 60.0])
  +Y = port/starboard symmetric (Y in [-15.5, +15.5], width = 31.0)
  +Z = up (Z in [0.0, 48.0], flat hull sole sits on Z = 0.0)
"""

import math
import numpy as np
import trimesh
import manifold3d as m3d
import cadquery as cq


# ==============================================================================
# Official #3DBenchy Calibration Dimensions & Core Parameters (mm & degrees)
# ==============================================================================
TOTAL_LEN = 60.0        # Overall length (X: 0.0 to 60.0)
TOTAL_WIDTH = 31.0      # Overall beam across gunwales (Y: -15.5 to +15.5)
TOTAL_HEIGHT = 48.0     # Overall height to chimney top (Z: 0.0 to 48.0)

# Hull sheer vertical landmarks
Z_STERN = 16.3          # Sheer height at stern X = 0
Z_MID_MIN = 15.2        # Minimum sheer saddle around X = 23
Z_BOW = 23.4            # Sheer height at bow tip X = 60

# Stern & Bow profile geometry
STERN_TILT_DEG = 16.5     # Lean of flat stern transom from vertical
X_BOW_BOT = 41.2          # Forefoot X at Z = 0
BOW_BOT_ANGLE_DEG = 40.0  # Official 40 deg bow overhang angle at Z = 0
BOW_TOP_ANGLE_DEG = 68.5  # Smooth convex stem angle near bow tip

# Gunwale / rub-rail & bulwarks
RUB_OFFSET = 0.65         # Outward step of gunwale rub-rail
RUB_BAND_H = 2.00         # Height of full-width rub-rail band below sheer
RUB_BEVEL_H = 0.70        # Printable bevel transition height below rub-rail
BULWARK_THICK = 1.50      # Hull bulwark wall thickness (1.50 + 0.65 = 2.15mm top rim)

# Flat horizontal deck floor (inner_hull carves the sloped bow interior naturally)
Z_DECK_FLAT = 12.05

# Cabin / Wheelhouse
X_CABIN_REAR_BASE = 20.00
CABIN_REAR_LEAN_DEG = 1.5   # Slight forward lean of rear cabin wall
X_CABIN_FRONT_BASE = 41.60
CABIN_FRONT_LEAN_DEG = 7.8  # Aft lean of front windshield from vertical
CABIN_W_BASE = 18.2         # Outer width at deck
CABIN_W_TOP = 16.8          # Outer width under roof
CABIN_WALL_T = 1.65

# Bridge Roof (balanced ~2.4 mm overhangs front & back, lengthwise-rectangular)
ROOF_SLOPE_DEG = 7.0
X_ROOF_AFT = 18.25
X_ROOF_FWD = 40.65
ROOF_WIDTH = 20.6
ROOF_CAMBER = 2.20
ROOF_THICK = 1.60
Z_ROOF_AFT_CROWN = 38.25

# Chimney (Official: 7.0mm collar OD, 5.0mm neck OD, 3.0mm ID, 11.0mm blind depth)
X_CHIMNEY_BASE = 27.8
CHIMNEY_TILT_DEG = 7.0
CHIMNEY_NECK_OD = 5.0
CHIMNEY_TOP_OD = 7.0
CHIMNEY_COLLAR_H = 2.8
CHIMNEY_ID = 3.0
CHIMNEY_HOLE_DEPTH = 11.0


# ==============================================================================
# Hull Parametric Curves & Waterline Lofting
# ==============================================================================
def z_sheer_fn(x):
    """Smooth continuous tugboat sheer curve Z_sheer(x) for x in [0, 60]."""
    x = np.asarray(x, dtype=float)
    z = np.empty_like(x)
    x_min_pos = 23.0
    m1 = x <= x_min_pos
    if np.any(m1):
        u = x[m1] / x_min_pos
        p0, p1, v0, v1 = Z_STERN, Z_MID_MIN, -2.0, 0.0
        z[m1] = (2*u**3 - 3*u**2 + 1)*p0 + (u**3 - 2*u**2 + u)*v0 + (-2*u**3 + 3*u**2)*p1 + (u**3 - u**2)*v1
    if np.any(~m1):
        u = (x[~m1] - x_min_pos) / (TOTAL_LEN - x_min_pos)
        p0, p1, v0, v1 = Z_MID_MIN, Z_BOW, 0.0, 15.0
        z[~m1] = (2*u**3 - 3*u**2 + 1)*p0 + (u**3 - 2*u**2 + u)*v0 + (-2*u**3 + 3*u**2)*p1 + (u**3 - u**2)*v1
    return z


def x_stern_fn(z):
    """Slanted flat stern transom X(z), reaching X = 0 at z = Z_STERN."""
    return (Z_STERN - z) * math.tan(math.radians(STERN_TILT_DEG))


def x_bow_base_fn(z):
    """Smooth convex bow stem X(z) of main hull (before +RUB_OFFSET gunwale step)."""
    x_top = TOTAL_LEN - RUB_OFFSET
    u = z / Z_BOW
    v0 = Z_BOW / math.tan(math.radians(BOW_BOT_ANGLE_DEG))
    v1 = Z_BOW / math.tan(math.radians(BOW_TOP_ANGLE_DEG))
    u_c = np.clip(u, 0.0, 1.0)
    val = ((2*u_c**3 - 3*u_c**2 + 1)*X_BOW_BOT
           + (u_c**3 - 2*u_c**2 + u_c)*v0
           + (-2*u_c**3 + 3*u_c**2)*x_top
           + (u_c**3 - u_c**2)*v1)
    above = u > 1.0
    if np.ndim(val) > 0 and np.any(above):
        val[above] = x_top + (u[above] - 1.0) * v1
    elif np.ndim(val) == 0 and above:
        val = x_top + (u - 1.0) * v1
    return val


def hull_half_beam_params(z):
    """Returns (y_max, y_stern, r_stern, t_max, c_shoulder) for main hull skin at height z."""
    z_ref = Z_MID_MIN
    w = min(max(z / z_ref, 0.0), 1.0)
    flare = 1.0 - (1.0 - w) ** 2.05
    y_sheer_skin = 0.5 * TOTAL_WIDTH - RUB_OFFSET  # 14.850 mm -> 31.000 mm across gunwales
    y_max = 9.25 + (y_sheer_skin - 9.25) * flare

    y_stern = 7.35 + (12.1 - 7.35) * (1.0 - (1.0 - w) ** 1.80)
    r_stern = 2.2 + 2.3 * w
    t_max = 0.50 + 0.05 * w  # Full forward-midbody tugboat shoulders alongside cabin

    w_bow = min(max(z / Z_BOW, 0.0), 1.0)
    c_shoulder = -0.24 + 0.30 * (w_bow ** 0.85)
    return y_max, y_stern, r_stern, t_max, c_shoulder


def sample_waterline_half(z, n_pts=180, inset=0.0):
    """
    Sample starboard half-waterline (y >= 0) from stern centerline (x_s, 0) to bow centerline (x_b, 0).
    """
    x_s = x_stern_fn(z) + inset * 1.05
    x_b = float(x_bow_base_fn(z)) - inset * 1.35
    y_max, y_stern, r_stern, t_max, c_shoulder = hull_half_beam_params(z)
    y_max = max(1.0, y_max - inset)
    y_stern = max(0.8, y_stern - inset)
    r_stern = max(0.5, min(r_stern - 0.5 * inset, y_stern - 0.2))

    x_mid = x_s + t_max * (x_b - x_s)

    beta = 0.15
    for _ in range(4):
        x_c = x_s + r_stern * (1.0 - math.sin(beta))
        dy_side = max(0.0, y_max - y_stern)
        m_slope = 2.0 * dy_side / max(2.0, x_mid - x_c)
        beta = math.atan(m_slope)
    x_c = x_s + r_stern * (1.0 - math.sin(beta))
    y_c = y_stern
    y_center = y_c - r_stern * math.cos(beta)
    x_center = x_s + r_stern
    y_flat = max(0.05, y_center)

    n_transom = 14
    n_corner = 24
    n_aft = 48
    n_fwd = n_pts - (n_transom + n_corner + n_aft) + 3

    t_tr = np.linspace(0.0, 1.0, n_transom)
    xa = np.full_like(t_tr, x_s)
    ya = y_flat * t_tr
    ma = np.zeros_like(t_tr)

    alpha = np.linspace(math.pi, 0.5 * math.pi + beta, n_corner)
    xb = x_center + r_stern * np.cos(alpha)
    yb = y_center + r_stern * np.sin(alpha)
    u_cr = np.linspace(0.0, 1.0, n_corner)
    mb = 3 * u_cr**2 - 2 * u_cr**3

    u_aft = np.linspace(0.0, 1.0, n_aft)
    xc = x_c + (x_mid - x_c) * u_aft
    yc = y_max - (y_max - y_c) * ((1.0 - u_aft) ** 2)
    mc = np.ones_like(u_aft)

    phi = np.linspace(0.0, 0.5 * math.pi, n_fwd)
    L_fwd = x_b - x_mid
    xd = x_mid + L_fwd * np.sin(phi)
    yd = y_max * np.cos(phi) * (1.0 + c_shoulder * (np.sin(phi) ** 2))
    yd[-1] = 0.0
    md = np.ones_like(phi)

    x = np.concatenate([xa[:-1], xb[:-1], xc[:-1], xd])
    y = np.concatenate([ya[:-1], yb[:-1], yc[:-1], yd])
    m = np.concatenate([ma[:-1], mb[:-1], mc[:-1], md])
    return x, y, m


def build_lofted_waterline_manifold(z_levels, n_half=180, with_rub_rail=True, inset=0.0):
    """Builds a closed watertight Manifold from horizontal waterlines across z_levels."""
    rings = []
    for z in z_levels:
        xh, yh, mh = sample_waterline_half(z, n_pts=n_half, inset=inset)
        if with_rub_rail and inset == 0.0:
            dx = np.gradient(xh)
            dy = np.gradient(yh)
            ds = np.hypot(dx, dy) + 1e-12
            nx = -dy / ds
            ny = dx / ds
            nx[0], ny[0] = -1.0, 0.0
            nx[-1], ny[-1] = 1.0, 0.0

            z_sh = z_sheer_fn(xh)
            z_bot_bevel = z_sh - (RUB_BAND_H + RUB_BEVEL_H)
            ramp = np.clip((z - z_bot_bevel) / RUB_BEVEL_H, 0.0, 1.0)
            off = RUB_OFFSET * ramp * mh
            xh = xh + nx * off
            yh = yh + ny * off
            yh[0] = 0.0
            yh[-1] = 0.0

        x_full = np.concatenate([xh[::-1], xh[1:-1]])
        y_full = np.concatenate([yh[::-1], -yh[1:-1]])
        z_full = np.full_like(x_full, z)
        rings.append(np.column_stack([x_full, y_full, z_full]))

    verts_grid = np.vstack(rings)
    R = len(z_levels)
    P = rings[0].shape[0]

    v_bot_center = np.array([[np.mean(rings[0][:, 0]), 0.0, z_levels[0]]])
    v_top_center = np.array([[np.mean(rings[-1][:, 0]), 0.0, z_levels[-1]]])
    idx_bot = R * P
    idx_top = R * P + 1
    verts = np.vstack([verts_grid, v_bot_center, v_top_center]).astype(np.float32)

    faces = []
    for r in range(R - 1):
        base0 = r * P
        base1 = (r + 1) * P
        for i in range(P):
            inext = (i + 1) % P
            v00 = base0 + i
            v01 = base0 + inext
            v10 = base1 + i
            v11 = base1 + inext
            faces.append([v00, v01, v11])
            faces.append([v00, v11, v10])

    for i in range(P):
        inext = (i + 1) % P
        faces.append([idx_bot, inext, i])

    top_base = (R - 1) * P
    for i in range(P):
        inext = (i + 1) % P
        faces.append([idx_top, top_base + i, top_base + inext])

    faces_arr = np.array(faces, dtype=np.uint32)
    mesh = m3d.Mesh(vert_properties=verts, tri_verts=faces_arr)
    return m3d.Manifold(mesh)


def cq_to_manifold(wp, tol=0.008, ang_tol=0.035):
    """Tessellate a CadQuery Workplane or Shape cleanly into a manifold3d.Manifold."""
    shape = wp.val() if hasattr(wp, "val") else wp
    v_list, f_list = shape.tessellate(tol, ang_tol)
    verts = np.array([[v.x, v.y, v.z] for v in v_list], dtype=np.float32)
    faces = np.array(f_list, dtype=np.uint32)
    tm = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    return m3d.Manifold(m3d.Mesh(
        vert_properties=np.asarray(tm.vertices, dtype=np.float32),
        tri_verts=np.asarray(tm.faces, dtype=np.uint32)
    ))


def build_extruded_xz_profile(xs, z_lows, z_highs, y_half=25.0):
    """Builds a Y-extruded solid [-y_half, +y_half] bounded between z_lows(x) and z_highs(x)."""
    poly_2d = []
    for x, zl in zip(xs, z_lows):
        poly_2d.append((float(x), float(zl)))
    for x, zh in zip(xs[::-1], z_highs[::-1]):
        poly_2d.append((float(x), float(zh)))
    wp = (cq.Workplane("XZ")
          .polyline(poly_2d).close()
          .extrude(2.0 * y_half, both=True))
    return cq_to_manifold(wp, tol=0.005)


# ==============================================================================
# Superstructure, Deck Fittings & Markings (CadQuery)
# ==============================================================================
def build_superstructure(hull_outer):
    parts_add = []
    parts_sub = []

    # 1. Cargo Box (Official: 12.0mm Y x 10.81mm exposed X outer; 8.0mm Y x 7.0mm X x 9.0mm Z inner)
    cargo_top_z = 14.9
    cargo_x0 = X_CABIN_REAR_BASE - 10.81  # 9.19 mm (leaves clean aft deck behind box)
    cargo_x1 = X_CABIN_REAR_BASE + 0.80
    cargo_outer = (cq.Workplane("XY")
                   .transformed(offset=(0.5*(cargo_x0 + cargo_x1), 0.0, 0.5*(5.0 + cargo_top_z)))
                   .box(cargo_x1 - cargo_x0, 12.0, cargo_top_z - 5.0))
    parts_add.append(cq_to_manifold(cargo_outer))

    pkt_x_center = cargo_x0 + 2.00 + 3.50
    pkt_z_bot = cargo_top_z - 9.00
    cargo_pocket = (cq.Workplane("XY")
                    .transformed(offset=(pkt_x_center, 0.0, 0.5*(pkt_z_bot + 20.0)))
                    .box(7.0, 8.0, 20.0 - pkt_z_bot))
    parts_sub.append(cq_to_manifold(cargo_pocket))

    # 2. Stern Vertical Socket (Official ID = 3.0 mm, integrated into stern gunwale, clipped inside hull_outer)
    stern_boss = (cq.Workplane("XY")
                  .workplane(offset=9.0)
                  .center(3.9, 0.0)
                  .circle(2.9)
                  .extrude(10.0))
    parts_add.append(cq_to_manifold(stern_boss) ^ hull_outer)

    stern_bore = (cq.Workplane("XY")
                  .workplane(offset=9.2)
                  .center(3.9, 0.0)
                  .circle(1.5)  # ID = 3.0 mm blind socket
                  .extrude(10.0))
    parts_sub.append(cq_to_manifold(stern_bore))

    # 3. Cabin / Wheelhouse
    z0_cab, z1_cab = 10.8, 40.5
    dz_cab = z1_cab - z0_cab

    tan_rear = math.tan(math.radians(CABIN_REAR_LEAN_DEG))
    tan_front = math.tan(math.radians(CABIN_FRONT_LEAN_DEG))
    slope_w = (CABIN_W_TOP - CABIN_W_BASE) / (37.5 - Z_DECK_FLAT)

    def cab_rect(z, wall_in=0.0):
        xr = X_CABIN_REAR_BASE + (z - Z_DECK_FLAT) * tan_rear + wall_in / math.cos(math.radians(CABIN_REAR_LEAN_DEG))
        xf = X_CABIN_FRONT_BASE - (z - Z_DECK_FLAT) * tan_front - wall_in / math.cos(math.radians(CABIN_FRONT_LEAN_DEG))
        w = CABIN_W_BASE + (z - Z_DECK_FLAT) * slope_w - 2.0 * wall_in
        return xr, xf, w

    xr0, xf0, w0 = cab_rect(z0_cab, 0.0)
    xr1, xf1, w1 = cab_rect(z1_cab, 0.0)
    cab_outer = (cq.Workplane("XY")
                 .workplane(offset=z0_cab)
                 .polyline([(xr0, -w0/2), (xf0, -w0/2), (xf0, w0/2), (xr0, w0/2)]).close()
                 .workplane(offset=dz_cab)
                 .polyline([(xr1, -w1/2), (xf1, -w1/2), (xf1, w1/2), (xr1, w1/2)]).close()
                 .loft(ruled=True))

    z0_in, z1_in = Z_DECK_FLAT, 40.0
    xri0, xfi0, wi0 = cab_rect(z0_in, CABIN_WALL_T)
    xri1, xfi1, wi1 = cab_rect(z1_in, CABIN_WALL_T)
    cab_inner = (cq.Workplane("XY")
                 .workplane(offset=z0_in)
                 .polyline([(xri0, -wi0/2), (xfi0, -wi0/2), (xfi0, wi0/2), (xri0, wi0/2)]).close()
                 .workplane(offset=z1_in - z0_in)
                 .polyline([(xri1, -wi1/2), (xfi1, -wi1/2), (xfi1, wi1/2), (xri1, wi1/2)]).close()
                 .loft(ruled=True))

    # Rear circular window exterior collar (Official: ID = 9.0 mm, OD = 11.0 mm)
    z_porthole = 29.0
    x_rear_at_port = X_CABIN_REAR_BASE + (z_porthole - Z_DECK_FLAT) * tan_rear
    porthole_collar = (cq.Workplane("YZ")
                       .workplane(offset=x_rear_at_port - 0.35)
                       .center(0.0, z_porthole)
                       .circle(5.5)   # OD = 11.0 mm
                       .extrude(1.8))

    cab_m = cq_to_manifold(cab_outer) + cq_to_manifold(porthole_collar) - cq_to_manifold(cab_inner)

    # Cabin Cutout A: Side Arched Doorways (10.5mm wide, balanced pillars, arch top at Z = 33.6)
    door_x0, door_x1 = 23.7, 34.2
    door_xc = 0.5 * (door_x0 + door_x1)
    door_r = 0.5 * (door_x1 - door_x0)  # 5.25 mm
    door_z_top = 33.6
    door_z_spring = door_z_top - door_r  # 28.35 mm
    door_wp = (cq.Workplane("XZ")
               .moveTo(door_x0, Z_DECK_FLAT)
               .lineTo(door_x0, door_z_spring)
               .threePointArc((door_xc, door_z_top), (door_x1, door_z_spring))
               .lineTo(door_x1, Z_DECK_FLAT)
               .close()
               .extrude(15.0, both=True))
    cab_m = cab_m - cq_to_manifold(door_wp)

    # Cabin Cutout B: Tapered Front Window (Official top horizontal bridge = 10.50 mm)
    win_z0, win_z1 = 24.2, 34.6
    _, _, w_at_z0 = cab_rect(win_z0, 0.0)
    _, _, w_at_z1 = cab_rect(win_z1, 0.0)
    pillar_w = 0.5 * (w_at_z1 - 10.50)
    hw1 = 5.25
    hw0 = 0.5 * w_at_z0 - pillar_w
    win_wp = (cq.Workplane("YZ")
              .workplane(offset=32.0)
              .polyline([(-hw0, win_z0), (hw0, win_z0), (hw1, win_z1), (-hw1, win_z1)])
              .close()
              .extrude(15.0))
    cab_m = cab_m - cq_to_manifold(win_wp)

    # Cabin Cutout C: Rear Circular Window Bore (Official ID = 9.0 mm)
    porthole_bore = (cq.Workplane("YZ")
                     .workplane(offset=x_rear_at_port - 2.0)
                     .center(0.0, z_porthole)
                     .circle(4.5)   # ID = 9.0 mm
                     .extrude(6.0))
    cab_m = cab_m - cq_to_manifold(porthole_bore)

    # 4. Arched Bridge Roof
    w_half = ROOF_WIDTH / 2.0
    th_rad = math.radians(ROOF_SLOPE_DEG)
    roof_len_sloped = (X_ROOF_FWD - X_ROOF_AFT) / math.cos(th_rad)

    roof_plane = cq.Plane(
        origin=(X_ROOF_AFT, 0.0, Z_ROOF_AFT_CROWN),
        xDir=(0.0, 1.0, 0.0),
        normal=(math.cos(th_rad), 0.0, math.sin(th_rad))
    )
    roof_wp = (cq.Workplane(roof_plane)
               .moveTo(-w_half, -ROOF_CAMBER)
               .threePointArc((0.0, 0.0), (w_half, -ROOF_CAMBER))
               .lineTo(w_half, -ROOF_CAMBER - ROOF_THICK)
               .threePointArc((0.0, -ROOF_THICK), (-w_half, -ROOF_CAMBER - ROOF_THICK))
               .close()
               .extrude(roof_len_sloped))
    roof_m = cq_to_manifold(roof_wp)

    roof_trim_wp = (cq.Workplane(roof_plane)
                    .moveTo(-15.0, -ROOF_CAMBER - ROOF_THICK * 0.5)
                    .threePointArc((0.0, -ROOF_THICK * 0.5), (15.0, -ROOF_CAMBER - ROOF_THICK * 0.5))
                    .lineTo(15.0, 15.0)
                    .lineTo(-15.0, 15.0)
                    .close()
                    .extrude(roof_len_sloped + 6.0, both=True))
    cab_m = cab_m - cq_to_manifold(roof_trim_wp)

    parts_add.append(cab_m)
    parts_add.append(roof_m)

    # 5. Chimney (Official 5.0 / 7.0 / 3.0 mm diameters, 11.0 mm depth, exact Z_max = 48.000 mm)
    z_chim_base = Z_ROOF_AFT_CROWN + (X_CHIMNEY_BASE - X_ROOF_AFT) * math.tan(th_rad)
    tilt_rad = math.radians(CHIMNEY_TILT_DEG)
    r_top = CHIMNEY_TOP_OD / 2.0
    s_top = (TOTAL_HEIGHT - z_chim_base - r_top * math.sin(tilt_rad)) / math.cos(tilt_rad)

    chim_plane = cq.Plane(
        origin=(X_CHIMNEY_BASE, 0.0, z_chim_base),
        xDir=(0.0, 1.0, 0.0),
        normal=(-math.sin(tilt_rad), 0.0, math.cos(tilt_rad))
    )
    chim_neck = (cq.Workplane(chim_plane)
                 .workplane(offset=-2.0)
                 .circle(CHIMNEY_NECK_OD / 2.0)
                 .extrude(s_top + 2.0 - CHIMNEY_COLLAR_H * 0.5))
    chim_collar = (cq.Workplane(chim_plane)
                   .workplane(offset=s_top - CHIMNEY_COLLAR_H)
                   .circle(CHIMNEY_TOP_OD / 2.0)
                   .extrude(CHIMNEY_COLLAR_H))
    chim_bore = (cq.Workplane(chim_plane)
                 .workplane(offset=s_top - CHIMNEY_HOLE_DEPTH)
                 .circle(CHIMNEY_ID / 2.0)
                 .extrude(CHIMNEY_HOLE_DEPTH + 1.0))

    chim_m = cq_to_manifold(chim_neck) + cq_to_manifold(chim_collar) - cq_to_manifold(chim_bore)
    parts_add.append(chim_m)

    # 6. Authentic Shallow Debossed Markings (0.12 mm depth)
    bot_txt_plane = cq.Plane(origin=(23.0, 0.0, 0.12), xDir=(1.0, 0.0, 0.0), normal=(0.0, 0.0, -1.0))
    bot_txt = cq.Workplane(bot_txt_plane).text("CT3D.xyz", fontsize=3.8, distance=0.25)
    parts_sub.append(cq_to_manifold(bot_txt, tol=0.015, ang_tol=0.08))

    st_rad = math.radians(STERN_TILT_DEG)
    z_plaque = 11.1
    x_plaque = x_stern_fn(z_plaque)
    stern_txt_plane = cq.Plane(
        origin=(x_plaque + 0.12 * math.cos(st_rad), 0.0, z_plaque - 0.12 * math.sin(st_rad)),
        xDir=(0.0, 1.0, 0.0),
        normal=(-math.cos(st_rad), 0.0, math.sin(st_rad))
    )
    stern_txt = cq.Workplane(stern_txt_plane).text("#3DBenchy", fontsize=1.8, distance=0.25)
    parts_sub.append(cq_to_manifold(stern_txt, tol=0.01, ang_tol=0.08))

    return parts_add, parts_sub


def build_hawseholes():
    """Builds full unbroken 6.0mm OD circular collars and 4.0mm ID through-bores for bow hawseholes."""
    x_h = 52.3
    z_sh_here = float(z_sheer_fn(x_h))
    z_h = z_sh_here - 3.25
    xh, yh, _ = sample_waterline_half(z_h, n_pts=240, inset=0.0)
    idx = int(np.argmin(np.abs(xh - x_h)))
    y_surf = float(yh[idx])
    dx = float(xh[min(idx+1, len(xh)-1)] - xh[max(idx-1, 0)])
    dy = float(yh[min(idx+1, len(yh)-1)] - yh[max(idx-1, 0)])
    ds = math.hypot(dx, dy)
    nx, ny = -dy / ds, dx / ds

    collars = []
    bores = []
    for sign in [1.0, -1.0]:
        p_surf = (x_h, sign * y_surf, z_h)
        n_dir = (nx, sign * ny, 0.0)
        pl = cq.Plane(origin=p_surf, normal=n_dir)
        col = (cq.Workplane(pl)
               .workplane(offset=-(BULWARK_THICK + 0.35))
               .circle(3.0)   # Official OD = 6.0 mm
               .extrude(BULWARK_THICK + 0.35 + 0.85))
        bore = (cq.Workplane(pl)
                .workplane(offset=-5.0)
                .circle(2.0)   # Official ID = 4.0 mm
                .extrude(10.0))
        collars.append(cq_to_manifold(col))
        bores.append(cq_to_manifold(bore))

    return collars, bores


def generate_benchy():
    # 1. Outer Hull + Gunwale Rub-Rail
    z_base = np.linspace(0.0, 25.5, 185)
    z_levels = np.unique(np.concatenate([z_base, [Z_STERN, Z_MID_MIN, Z_BOW]]))
    hull_raw = build_lofted_waterline_manifold(z_levels, n_half=180, with_rub_rail=True, inset=0.0)

    xs_trim = np.linspace(-5.0, 65.0, 351)
    zs_sheer = z_sheer_fn(np.clip(xs_trim, 0.0, 60.0))
    zs_low = np.full_like(xs_trim, -1.0)
    sheer_clip = build_extruded_xz_profile(xs_trim, zs_low, zs_sheer, y_half=25.0)
    hull_outer = hull_raw ^ sheer_clip

    # 2. Cut flat sunken deck recess inside bulwarks (inner_hull smoothly forms curved bow interior)
    z_deck_levels = np.linspace(Z_DECK_FLAT, 26.5, 120)
    inner_hull = build_lofted_waterline_manifold(z_deck_levels, n_half=145, with_rub_rail=False, inset=BULWARK_THICK)
    hull = hull_outer - inner_hull

    # 3. Add Bow Hawsehole Collars
    collars, bores = build_hawseholes()
    for c in collars:
        hull = hull + (c ^ sheer_clip)

    # 4. Add Superstructure & Cut Pockets/Bores/Markings
    parts_add, parts_sub = build_superstructure(hull_outer)
    model = hull
    for p in parts_add:
        model = model + p
    for p in parts_sub:
        model = model - p
    for b in bores:
        model = model - b

    parts = model.decompose()
    if len(parts) > 1:
        model = max(parts, key=lambda p: p.volume())
    out_mesh = model.to_mesh()
    tm = trimesh.Trimesh(
        vertices=np.asarray(out_mesh.vert_properties[:, :3], dtype=np.float64),
        faces=np.asarray(out_mesh.tri_verts, dtype=np.int64),
        process=False
    )
    return tm


if __name__ == "__main__":
    tm = generate_benchy()
    out_path = "/home/agent/out/benchy.stl"
    tm.export(out_path)
    print(f"Exported {out_path}")
    print(f"Watertight: {tm.is_watertight}, Winding consistent: {tm.is_winding_consistent}")
    print(f"Components: {len(tm.split(only_watertight=False))}")
    print(f"Vertices: {len(tm.vertices)}, Faces: {len(tm.faces)}")
    print(f"Bounds: min={tm.bounds[0].round(4)}, max={tm.bounds[1].round(4)}")
    print(f"Extents: {tm.extents.round(4)}")
    print(f"Volume: {tm.volume:.1f} mm^3 ({tm.volume/1000:.2f} cm^3)")
