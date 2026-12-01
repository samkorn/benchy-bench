import numpy as np
import shapely.geometry as sg
import manifold3d as mf
import trimesh
from scipy.interpolate import PchipInterpolator


def build_hull_with_rub_rail(n_v=72, n_phi=260):
    """
    Build the outer hull WITH the rub rail integrated directly into the surface grid.
    """
    assert n_phi % 2 == 0
    phi_full = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)

    # Planform curve parameterized by phi in [0, pi] (bow=0 to stern=pi)
    phi_ctrl = np.linspace(0, np.pi, 15)
    s_p = np.array([
        1.000, 0.991, 0.960, 0.900, 0.810, 0.695, 0.565,
        0.430, 0.300, 0.185, 0.095, 0.040, 0.012, 0.002, 0.000
    ])
    w_p = np.array([
        0.000, 0.088, 0.238, 0.438, 0.658, 0.855, 0.980,
        1.000, 0.965, 0.895, 0.800, 0.680, 0.515, 0.285, 0.000
    ])

    interp_s = PchipInterpolator(phi_ctrl, s_p)
    interp_w = PchipInterpolator(phi_ctrl, w_p)

    s_loop = np.zeros(n_phi)
    w_loop = np.zeros(n_phi)
    for i, ph in enumerate(phi_full):
        if ph <= np.pi:
            s_loop[i] = float(interp_s(ph))
            w_loop[i] = float(interp_w(ph))
        else:
            ph_m = 2 * np.pi - ph
            s_loop[i] = float(interp_s(ph_m))
            w_loop[i] = -float(interp_w(ph_m))

    # Sheer line Z_sheer(s):
    s_z = np.array([0.00, 0.15, 0.34, 0.55, 0.74, 0.89, 1.00])
    z_z = np.array([15.8, 14.9, 14.5, 15.1, 16.6, 18.6, 20.3])
    interp_z_sheer = PchipInterpolator(s_z, z_z)
    z_sheer_loop = interp_z_sheer(np.clip(s_loop, 0.0, 1.0))

    half_beam_max = 14.85
    rail_h = 1.45
    rail_out = 0.65

    # Smooth cubic Bezier bow stem curve (P0 horizontal tangent at Z=0 -> P3 at sheer top before rail)
    t_bez = np.linspace(0.0, 1.0, 300)
    P0 = np.array([43.5, 0.0])
    P1 = np.array([48.0, 0.0])
    P2 = np.array([52.2, 8.6])
    P3 = np.array([59.35, 20.3])
    bez = (
        ((1 - t_bez) ** 3)[:, None] * P0
        + (3 * ((1 - t_bez) ** 2) * t_bez)[:, None] * P1
        + (3 * (1 - t_bez) * (t_bez ** 2))[:, None] * P2
        + (t_bez ** 3)[:, None] * P3
    )
    zf_bez = bez[:, 1] / 20.3
    x_bez = bez[:, 0]
    interp_x_bow = PchipInterpolator(zf_bez, x_bez)

    def x_stern_at_frac(zf):
        return 5.4 - (5.4 - 0.65) * zf

    def x_bow_at_frac(zf):
        return interp_x_bow(np.clip(zf, 0.0, 1.0))

    def y_scale_at_frac(zf):
        return half_beam_max * (0.61 + 0.39 * (0.75 * np.sin(0.5 * np.pi * (zf ** 0.58)) + 0.25 * zf))

    u_lin = np.linspace(0, 1, n_v)
    zf_body_top = (z_sheer_loop - rail_h) / z_sheer_loop

    rings = []
    for iv in range(n_v):
        frac_in_body = u_lin[iv] ** 1.45
        zf = frac_in_body * zf_body_top
        z_ring = zf * z_sheer_loop
        xs = x_stern_at_frac(zf)
        xb = x_bow_at_frac(zf)
        ys = y_scale_at_frac(zf)
        px = xs + s_loop * (xb - xs)
        py = ys * w_loop
        rings.append(np.column_stack([px, py, z_ring]))

    xs_top = x_stern_at_frac(1.0)
    xb_top = float(x_bow_at_frac(1.0))
    top_body_xy = np.column_stack([xs_top + s_loop * (xb_top - xs_top), half_beam_max * w_loop])

    prev_p = np.roll(top_body_xy, 1, axis=0)
    next_p = np.roll(top_body_xy, -1, axis=0)
    tang = next_p - prev_p
    tang_u = tang / np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    norm_xy = np.stack([tang_u[:, 1], -tang_u[:, 0]], axis=1)

    rings_body = list(rings)
    rings_body.append(np.column_stack([top_body_xy[:, 0], top_body_xy[:, 1], z_sheer_loop]))

    rail_steps = [
        (rail_out, -rail_h + rail_out),
        (rail_out, -0.20),
        (rail_out - 0.20, 0.0),
    ]
    for dn, dz in rail_steps:
        zf = np.clip((z_sheer_loop + dz) / z_sheer_loop, 0.0, 1.0)
        xs = x_stern_at_frac(zf)
        xb = x_bow_at_frac(zf)
        ys = y_scale_at_frac(zf)
        bx = xs + s_loop * (xb - xs) + dn * norm_xy[:, 0]
        by = ys * w_loop + dn * norm_xy[:, 1]
        bz = z_sheer_loop + dz
        rings.append(np.column_stack([bx, by, bz]))

    outer_rail = rings[-2]
    x_min, x_max = outer_rail[:, 0].min(), outer_rail[:, 0].max()
    y_max = np.abs(outer_rail[:, 1]).max()
    sx = 60.0 / (x_max - x_min)
    sy = 15.50 / y_max
    for r in rings:
        r[:, 0] = (r[:, 0] - x_min) * sx
        r[:, 1] = r[:, 1] * sy
    for r in rings_body:
        r[:, 0] = (r[:, 0] - x_min) * sx
        r[:, 1] = r[:, 1] * sy

    def rings_to_manifold(ring_list):
        n_r = len(ring_list)
        verts = np.vstack(ring_list)
        idx_bot = len(verts)
        idx_top = len(verts) + 1
        bot_c = np.array([[0.5 * (ring_list[0][:, 0].min() + ring_list[0][:, 0].max()), 0.0, 0.0]])
        top_c = np.array([[0.5 * (ring_list[-1][:, 0].min() + ring_list[-1][:, 0].max()), 0.0, float(np.mean(ring_list[-1][:, 2]))]])
        verts = np.vstack([verts, bot_c, top_c])

        faces = []
        for ir in range(n_r - 1):
            r0, r1 = ir * n_phi, (ir + 1) * n_phi
            for ip in range(n_phi):
                ip_n = (ip + 1) % n_phi
                a, b = r0 + ip, r0 + ip_n
                c, d = r1 + ip_n, r1 + ip
                faces.append([a, b, c])
                faces.append([a, c, d])
        for ip in range(n_phi):
            ip_n = (ip + 1) % n_phi
            faces.append([idx_bot, ip_n, ip])
        rt = (n_r - 1) * n_phi
        for ip in range(n_phi):
            ip_n = (ip + 1) % n_phi
            faces.append([idx_top, rt + ip, rt + ip_n])

        return mesh_to_manifold(verts, np.array(faces, dtype=np.int32))

    hull_full = rings_to_manifold(rings)
    hull_body = rings_to_manifold(rings_body)
    return hull_full, hull_body, rings_body[-1]


def mesh_to_manifold(verts, faces):
    m = mf.Mesh(vert_properties=verts.astype(np.float32), tri_verts=faces.astype(np.uint32))
    man = mf.Manifold(m)
    if man.volume() < 0:
        faces = faces[:, [0, 2, 1]]
        m = mf.Mesh(vert_properties=verts.astype(np.float32), tri_verts=faces.astype(np.uint32))
        man = mf.Manifold(m)
    return man


def rounded_rect_polygon(cx, cy, wx, wy, r, n_arc=16):
    hx, hy = wx / 2.0, wy / 2.0
    r = min(r, hx - 1e-4, hy - 1e-4)
    corners = [
        (cx + hx - r, cy + hy - r, 0.0, 0.5 * np.pi),
        (cx - hx + r, cy + hy - r, 0.5 * np.pi, np.pi),
        (cx - hx + r, cy - hy + r, np.pi, 1.5 * np.pi),
        (cx + hx - r, cy - hy + r, 1.5 * np.pi, 2.0 * np.pi),
    ]
    pts = []
    for ox, oy, a0, a1 in corners:
        ang = np.linspace(a0, a1, n_arc, endpoint=True)
        for a in ang:
            pts.append((ox + r * np.cos(a), oy + r * np.sin(a)))
    return np.array(pts)


def make_lofted_box(z_levels, x_min_fn, x_max_fn, half_y_fn, r_fn, n_arc=12):
    rings = []
    for z in z_levels:
        x0 = x_min_fn(z)
        x1 = x_max_fn(z)
        hy = half_y_fn(z)
        r = r_fn(z)
        pts2d = rounded_rect_polygon(0.5 * (x0 + x1), 0.0, x1 - x0, 2.0 * hy, r, n_arc=n_arc)
        pts3d = np.column_stack([pts2d, np.full(len(pts2d), z)])
        rings.append(pts3d)

    n_z = len(rings)
    n_p = len(rings[0])
    verts = np.vstack(rings)
    idx_bot = len(verts)
    idx_top = len(verts) + 1
    bot_c = np.mean(rings[0], axis=0, keepdims=True)
    top_c = np.mean(rings[-1], axis=0, keepdims=True)
    verts = np.vstack([verts, bot_c, top_c])

    faces = []
    for iz in range(n_z - 1):
        r0 = iz * n_p
        r1 = (iz + 1) * n_p
        for ip in range(n_p):
            ip_n = (ip + 1) % n_p
            a, b = r0 + ip, r0 + ip_n
            c, d = r1 + ip_n, r1 + ip
            faces.append([a, b, c])
            faces.append([a, c, d])
    for ip in range(n_p):
        ip_n = (ip + 1) % n_p
        faces.append([idx_bot, ip_n, ip])
    rt = (n_z - 1) * n_p
    for ip in range(n_p):
        ip_n = (ip + 1) % n_p
        faces.append([idx_top, rt + ip, rt + ip_n])

    return mesh_to_manifold(verts, np.array(faces, dtype=np.int32))


def extrude_rounded_rect(wx, wy, r, depth, n_arc=12):
    pts2d = rounded_rect_polygon(0, 0, wx, wy, r, n_arc=n_arc)
    cs = mf.CrossSection([pts2d.tolist()])
    return mf.Manifold.extrude(cs, depth)


def build_benchy():
    # 1. Outer Hull + Integrated Rub Rail
    hull_full, hull_body, sheer_pts = build_hull_with_rub_rail(n_v=72, n_phi=260)

    # 2. Hollow out Deck & Bulwarks
    Z_deck = 10.5
    bulwark_t = 2.05
    sheer_poly = sg.Polygon(sheer_pts[:, :2])

    cs_deck = hull_body.slice(Z_deck).to_polygons()
    poly_deck = max([sg.Polygon(p) for p in cs_deck], key=lambda p: p.area)
    inner_deck = poly_deck.buffer(-bulwark_t, resolution=16)
    inner_sheer = sheer_poly.buffer(-bulwark_t, resolution=16)

    def resample_ccw_bow(poly, n=180):
        coords = np.array(poly.exterior.coords[:-1])
        if not sg.LinearRing(coords).is_ccw:
            coords = coords[::-1]
        diffs = np.diff(np.vstack([coords, coords[0]]), axis=0)
        seg = np.linalg.norm(diffs, axis=1)
        cum = np.concatenate([[0], np.cumsum(seg)])
        total = cum[-1]
        ts = np.linspace(0, total, n, endpoint=False)
        pts = []
        for t in ts:
            idx = min(np.searchsorted(cum, t, side='right') - 1, len(coords) - 1)
            f = (t - cum[idx]) / max(seg[idx], 1e-9)
            p0 = coords[idx]
            p1 = coords[(idx + 1) % len(coords)]
            pts.append(p0 + f * (p1 - p0))
        pts = np.array(pts)
        bow_idx = int(np.argmax(pts[:, 0] - 0.5 * np.abs(pts[:, 1])))
        return np.roll(pts, -bow_idx, axis=0)

    ring_bot = resample_ccw_bow(inner_deck, 180)
    ring_top = resample_ccw_bow(inner_sheer, 180)
    ring_hi = ring_top + 0.35 * (ring_top - ring_bot)
    rings_well = [
        np.column_stack([ring_bot, np.full(len(ring_bot), Z_deck)]),
        np.column_stack([ring_top, np.full(len(ring_top), 17.5)]),
        np.column_stack([ring_hi, np.full(len(ring_hi), 26.0)]),
    ]
    n_p = len(ring_bot)
    v_w = np.vstack(rings_well)
    ib = len(v_w)
    it = len(v_w) + 1
    v_w = np.vstack([v_w, np.mean(rings_well[0], axis=0, keepdims=True), np.mean(rings_well[-1], axis=0, keepdims=True)])
    f_w = []
    for iz in range(2):
        r0, r1 = iz * n_p, (iz + 1) * n_p
        for ip in range(n_p):
            ip_n = (ip + 1) % n_p
            f_w.append([r0 + ip, r0 + ip_n, r1 + ip_n])
            f_w.append([r0 + ip, r1 + ip_n, r1 + ip])
    for ip in range(n_p):
        ip_n = (ip + 1) % n_p
        f_w.append([ib, ip_n, ip])
    rt = 2 * n_p
    for ip in range(n_p):
        ip_n = (ip + 1) % n_p
        f_w.append([it, rt + ip, rt + ip_n])
    well_cut = mesh_to_manifold(v_w, np.array(f_w, dtype=np.int32))

    boat = hull_full - well_cut

    # 3. Cargo Box on Aft Deck:
    # Outer: 10.81 (X) x 12.00 (Y), Inner: 7.00 (X) x 8.00 (Y), Depth: 9.00 mm
    box_x0 = 5.75
    box_cx = box_x0 + 0.5 * 10.81
    box_top_z = 14.5
    box_depth = 9.0
    box_bot_z = box_top_z - box_depth

    box_outer = mf.Manifold.cube([10.81, 12.00, box_top_z - 4.5], center=True).translate([box_cx, 0, 4.5 + 0.5 * (box_top_z - 4.5)])
    box_inner = mf.Manifold.cube([7.00, 8.00, box_depth + 1.0], center=True).translate([box_cx, 0, box_bot_z + 0.5 * (box_depth + 1.0)])
    boat = (boat + box_outer) - box_inner

    # 4. Stern Flagpole Pipe (blended cleanly into inner stern bulwark at Y=0):
    cs_12 = hull_body.slice(12.2).to_polygons()
    poly_12 = max([sg.Polygon(p) for p in cs_12], key=lambda p: p.area)
    x_stern_outer_12 = np.array(poly_12.exterior.coords)[:, 0].min()
    pipe_cx = float(x_stern_outer_12 + 2.05)  # ~3.85 mm; min_X = 2.20 > 1.80!
    stern_pipe_outer = mf.Manifold.cylinder(15.7 - 11.8, 1.65, 1.65, 40).translate([pipe_cx, 0.0, 11.8])
    stern_pipe_hole = mf.Manifold.cylinder(4.4, 1.00, 1.00, 40).translate([pipe_cx, 0.0, 11.7])
    boat = (boat + stern_pipe_outer) - stern_pipe_hole

    # 5. Bow Hawseholes (Port & Starboard) at X = 52.0, Z = 14.9
    Z_hawse = 14.9
    X_hawse = 52.0

    def get_stbd_pt_at(z_val, x_target):
        cs = hull_body.slice(z_val).to_polygons()
        poly = max([sg.Polygon(p) for p in cs], key=lambda p: p.area)
        coords = np.array(poly.exterior.coords[:-1])
        stbd = coords[coords[:, 1] > 0.3]
        idx = int(np.argmin(np.abs(stbd[:, 0] - x_target)))
        return stbd, idx

    stbd_m, idx_m = get_stbd_pt_at(Z_hawse, X_hawse)
    hx, hy = stbd_m[idx_m]
    p_prev = stbd_m[max(idx_m - 2, 0)]
    p_next = stbd_m[min(idx_m + 2, len(stbd_m) - 1)]
    t_xy = p_next - p_prev
    n_xy = np.array([-t_xy[1], t_xy[0]])
    if n_xy[1] < 0:
        n_xy = -n_xy
    n_xy = n_xy / np.linalg.norm(n_xy)

    stbd_lo, idx_lo = get_stbd_pt_at(Z_hawse - 0.8, hx)
    stbd_hi, idx_hi = get_stbd_pt_at(Z_hawse + 0.8, hx)
    d_n = np.dot(stbd_hi[idx_hi] - stbd_lo[idx_lo], n_xy)
    flare_angle_rad = np.arctan2(d_n, 1.6)

    n_3d = np.array([
        n_xy[0] * np.cos(flare_angle_rad),
        n_xy[1] * np.cos(flare_angle_rad),
        -np.sin(flare_angle_rad),
    ])
    n_3d = n_3d / np.linalg.norm(n_3d)
    yaw_deg = float(np.degrees(np.arctan2(n_xy[1], n_xy[0])))
    pitch_deg = float(np.degrees(np.arcsin(-n_3d[2])))

    hawse_prof = [
        [2.00, -2.05],
        [2.32, -2.05],
        [2.32, -0.35],
        [2.78,  0.00],
        [2.78,  0.22],
        [2.50,  0.48],
        [2.00,  0.48],
    ]
    ring_base = mf.Manifold.revolve(mf.CrossSection([hawse_prof]), 48).rotate([0, 90, 0]).rotate([0, pitch_deg, 0])
    for side in [1, -1]:
        ring_oriented = ring_base.rotate([0, 0, side * yaw_deg])
        boat = boat + ring_oriented.translate([hx, side * hy, Z_hawse])

    for side in [1, -1]:
        hole_cyl = mf.Manifold.cylinder(9.0, 2.0, 2.0, 48, center=True)  # Ø4.00 mm
        hole_oriented = hole_cyl.rotate([0, 90, 0]).rotate([0, pitch_deg, 0]).rotate([0, 0, side * yaw_deg])
        boat = boat - hole_oriented.translate([hx, side * hy, Z_hawse])

    # 6. Cabin (Wheelhouse):
    # Base half-width 9.3 mm (18.6 mm), Top half-width 8.2 mm (16.4 mm) -> ~2.4 deg inward taper
    wall_t = 2.0
    z_cab = np.linspace(9.8, 36.2, 16)
    x_min_fn = lambda z: 18.0 + (19.4 - 18.0) * (z - 10.5) / (36.0 - 10.5)
    x_max_fn = lambda z: 41.8 + (38.0 - 41.8) * (z - 10.5) / (36.0 - 10.5)
    hy_fn = lambda z: 9.3 + (8.2 - 9.3) * (z - 10.5) / (36.0 - 10.5)
    r_fn = lambda z: 1.7

    cabin_outer = make_lofted_box(z_cab, x_min_fn, x_max_fn, hy_fn, r_fn, n_arc=14)
    z_cab_in = np.linspace(10.5, 36.0, 14)
    cabin_inner = make_lofted_box(
        z_cab_in,
        lambda z: x_min_fn(z) + wall_t,
        lambda z: x_max_fn(z) - wall_t,
        lambda z: hy_fn(z) - wall_t,
        lambda z: 0.9,
        n_arc=12,
    )
    cabin = cabin_outer - cabin_inner

    # Front Window: width=12.6, Z=22.1..31.1 (height=9.0), R=1.8
    fw = extrude_rounded_rect(9.0, 12.6, 1.8, 12.0, n_arc=14)
    fw = fw.rotate([0, 90, 0]).translate([33.5, 0.0, 26.6])
    cabin = cabin - fw

    # Rear Window: width=11.6, Z=22.4..30.4 (height=8.0), R=1.6
    rw = extrude_rounded_rect(8.0, 11.6, 1.6, 10.0, n_arc=14)
    rw = rw.rotate([0, 90, 0]).translate([14.0, 0.0, 26.4])
    cabin = cabin - rw

    # Port & Starboard Arched Doorways:
    door_x0, door_x1 = 24.6, 33.2
    door_cx = 0.5 * (door_x0 + door_x1)
    door_r = 0.5 * (door_x1 - door_x0)
    door_z_arch_base = 26.7
    ang_d = np.linspace(0, np.pi, 36)
    door_poly = [[door_x0, 9.8], [door_x1, 9.8]]
    for a in ang_d:
        door_poly.append([door_cx + door_r * np.cos(a), door_z_arch_base + door_r * np.sin(a)])
    door_cs = mf.CrossSection([door_poly])
    door_cut = mf.Manifold.extrude(door_cs, 24.0).rotate([90, 0, 0]).translate([0.0, 12.0, 0.0])
    cabin = cabin - door_cut

    boat = boat + cabin

    # 7. Bridge Roof:
    # Length = 23.00 mm (X from 17.4 to 40.4), Width = 19.6 mm (Y=-9.8..+9.8), R=1.6
    roof_2d = rounded_rect_polygon(28.9, 0.0, 23.00, 19.6, 1.6, n_arc=14)
    y_arch = np.linspace(-11.0, 11.0, 65)
    z_top_arch = 36.85 - 1.15 * (y_arch / 9.8) ** 2
    z_bot_arch = z_top_arch - 1.95
    arch_poly = np.vstack([
        np.column_stack([y_arch, z_bot_arch]),
        np.column_stack([y_arch[::-1], z_top_arch[::-1]]),
    ])
    slab = mf.Manifold.extrude(mf.CrossSection([arch_poly.tolist()]), 28.0)
    mat_slab = np.array([
        [0, 0, 1, 15.0],
        [1, 0, 0, 0.0],
        [0, 1, 0, 0.0],
    ], dtype=np.float32)
    slab = slab.transform(mat_slab)
    tilt_deg = -np.degrees(np.arctan2(0.6, 23.0))
    slab = slab.translate([-17.4, 0, -36.85]).rotate([0, tilt_deg, 0]).translate([17.4, 0, 36.85])

    roof_plan = mf.Manifold.extrude(mf.CrossSection([roof_2d.tolist()]), 15.0).translate([0, 0, 30.0])
    roof = slab ^ roof_plan
    boat = boat + roof

    # 8. Chimney:
    # X = 22.5, Y = 0.0 -> rear at 19.0 (1.6mm from rear roof edge 17.4)
    # Top at EXACT Z = 48.00 mm, bore Ø3.00 mm, depth 11.00 mm (Z=37.00..48.00)
    chim_prof = [
        [0.0, 35.0],
        [3.05, 35.0],
        [3.05, 45.75],
        [3.50, 46.20],
        [3.50, 48.00],
        [1.50, 48.00],
        [1.50, 37.00],
        [0.0, 37.00],
    ]
    chimney = mf.Manifold.revolve(mf.CrossSection([chim_prof]), 64).translate([22.5, 0.0, 0.0])
    boat = boat + chimney

    mesh = boat.to_mesh()
    verts = mesh.vert_properties[:, :3]
    faces = mesh.tri_verts
    tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    return tm, boat


if __name__ == "__main__":
    tm, man = build_benchy()
    out_path = "/home/agent/out/benchy.stl"
    tm.export(out_path)
    reloaded = trimesh.load(out_path)
    print(f"Manifold status: {man.status()}, manifold volume: {man.volume():.2f}")
    print(f"Exported {out_path}")
    print(f"Raw watertight: {tm.is_watertight}, Reloaded STL watertight: {reloaded.is_watertight}")
    print(f"Faces: {len(reloaded.faces)}, Volume: {reloaded.volume:.2f} mm^3")
    print(f"Bounds min: {reloaded.bounds[0]}, max: {reloaded.bounds[1]}")
    print(f"Extents (L, W, H): {reloaded.extents}")
