#!/usr/bin/env python3
"""3DBenchy (3D-printing benchmark tugboat) reconstruction from memory.

Built as parametric lofted/lathe meshes, combined with manifold booleans.
Units mm.  +X = bow, +Z up, hull bottom at Z=0, stern at X=0, centred on Y=0.
Overall: 60 x 31 x 48 mm.
"""
import os
import numpy as np
from scipy.interpolate import PchipInterpolator
import trimesh
from shapely.geometry import Polygon
from trimesh.transformations import rotation_matrix
from trimesh.creation import cylinder

os.makedirs('/home/agent/out', exist_ok=True)
OUT = '/home/agent/out/benchy.stl'
NS = 72          # points per loft loop

# ---------------------------------------------------------------- mesh helpers
def resample_loop(pts, N=NS):
    """Resample a closed 3D polyline to N equally spaced points."""
    pts = np.asarray(pts, float)
    closed = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    tot = cum[-1]
    tgt = np.arange(N) * (tot / N)
    idx = np.clip(np.searchsorted(cum, tgt, side='right') - 1, 0, len(seg) - 1)
    den = np.maximum(seg[idx], 1e-15)
    fr = (tgt - cum[idx]) / den
    return closed[idx] + fr[:, None] * (closed[idx + 1] - closed[idx])


def loft(sections):
    """Solid from stacked closed loops (equal point count), fan-capped ends."""
    sections = [np.asarray(s, float) for s in sections]
    n, N = len(sections), len(sections[0])
    assert all(len(s) == N for s in sections)
    verts = np.vstack(sections).copy()
    faces = []
    for i in range(n - 1):
        for j in range(N):
            j2 = (j + 1) % N
            a, b, c, d = i * N + j, i * N + j2, (i + 1) * N + j2, (i + 1) * N + j
            faces.append((a, b, c))
            faces.append((a, c, d))
    ci = len(verts)
    verts = np.vstack([verts, sections[0].mean(axis=0)])
    for j in range(N):
        j2 = (j + 1) % N
        faces.append((ci, j2, j))
    ci = len(verts)
    verts = np.vstack([verts, sections[-1].mean(axis=0)])
    base = (n - 1) * N
    for j in range(N):
        j2 = (j + 1) % N
        faces.append((ci, base + j, base + j2))
    m = trimesh.Trimesh(vertices=verts, faces=np.array(faces), process=False)
    if not m.is_winding_consistent:
        m.fix_normals()
    if m.volume < 0:
        m.invert()
    return m


def lathe(profile, n=72):
    """Solid of revolution about the Z axis from a closed (r,z) profile."""
    prof = np.asarray(profile, float)
    M = len(prof)
    verts, kinds = [], []
    for r, z in prof:
        if r < 1e-9:
            kinds.append(('pole', len(verts)))
            verts.append((0.0, 0.0, z))
        else:
            ang = 2.0 * np.pi * np.arange(n) / n
            st = len(verts)
            verts.extend([(r * np.cos(a), r * np.sin(a), z) for a in ang])
            kinds.append(('ring', st))
    verts = np.array(verts)
    faces = []
    for i in range(M):
        j = (i + 1) % M
        t1, i1 = kinds[i]
        t2, i2 = kinds[j]
        if t1 == 'ring' and t2 == 'ring':
            for k in range(n):
                k2 = (k + 1) % n
                a, b, c, d = i1 + k, i1 + k2, i2 + k2, i2 + k
                faces.append((a, b, c))
                faces.append((a, c, d))
        elif t1 == 'pole' and t2 == 'ring':
            for k in range(n):
                k2 = (k + 1) % n
                faces.append((i1, i2 + k2, i2 + k))
        elif t1 == 'ring' and t2 == 'pole':
            for k in range(n):
                k2 = (k + 1) % n
                faces.append((i1 + k, i1 + k2, i2))
    m = trimesh.Trimesh(vertices=verts, faces=np.array(faces), process=False)
    if not m.is_winding_consistent:
        m.fix_normals()
    if m.volume < 0:
        m.invert()
    return m


def prism(loop2d, origin, ua, va, wa, w0, w1):
    """Extrude a (convex) 2D loop along direction wa between w0 and w1."""
    origin = np.asarray(origin, float)
    ua = np.asarray(ua, float)
    va = np.asarray(va, float)
    wa = np.asarray(wa, float)
    pts = np.asarray(loop2d, float)

    def sec(w):
        arr = np.zeros((len(pts), 3))
        arr[:] = origin
        arr += pts[:, 0:1] * ua
        arr += pts[:, 1:2] * va
        arr += (wa * w)
        return arr
    return loft([resample_loop(sec(w0)), resample_loop(sec(w1))])


def rr2d(cx, cy, hl, hw, r):
    """CCW rounded rectangle in 2D."""
    p = []
    p.append((cx - (hl - r), cy - hw))
    p.append((cx + (hl - r), cy - hw))
    for a in np.linspace(-np.pi / 2, 0, 7)[1:]:
        p.append((cx + (hl - r) + r * np.cos(a), cy - (hw - r) + r * np.sin(a)))
    p.append((cx + hl, cy + (hw - r)))
    for a in np.linspace(0, np.pi / 2, 7)[1:]:
        p.append((cx + (hl - r) + r * np.cos(a), cy + (hw - r) + r * np.sin(a)))
    p.append((cx - (hl - r), cy + hw))
    for a in np.linspace(np.pi / 2, np.pi, 7)[1:]:
        p.append((cx - (hl - r) + r * np.cos(a), cy + (hw - r) + r * np.sin(a)))
    p.append((cx - hl, cy - (hw - r)))
    for a in np.linspace(np.pi, 1.5 * np.pi, 7)[1:]:
        p.append((cx - (hl - r) + r * np.cos(a), cy - (hw - r) + r * np.sin(a)))
    return p


def check(m, name):
    print('  %-14s watertight=%-5s vol=%9.1f faces=%6d' %
          (name, m.is_watertight, m.volume, len(m.faces)))
    assert m.is_watertight, name + ' not watertight'
    assert m.volume > 0, name + ' bad volume'
    return m


def bdiff(a, *rest):
    return trimesh.boolean.difference([a] + list(rest), engine='manifold')


def buni(meshes):
    return trimesh.boolean.union(list(meshes), engine='manifold')


# ---------------------------------------------------------------- hull curves
Hc = PchipInterpolator(*zip(*[(0, 10.6), (8, 11.0), (20, 11.3), (32, 11.8), (40, 12.6),
                              (45, 13.6), (50, 15.4), (54, 17.2), (57, 18.5), (59, 19.25),
                              (60, 19.5)]))          # deck sheer
Bc = PchipInterpolator(*zip(*[(0, 0.0), (28, 0.0), (34, 0.05), (38, 0.35), (42, 0.95),
                              (46, 1.9), (50, 3.5), (53, 5.3), (55, 7.3), (56.5, 9.5),
                              (57.8, 12.2), (58.7, 15.0), (59.4, 17.4), (60, 19.0)]))  # keel / stem
Wc = PchipInterpolator(*zip(*[(0, 12.6), (6, 14.1), (14, 15.2), (24, 15.5), (34, 15.35),
                              (42, 14.6), (48, 13.2), (52, 11.6), (55, 9.4), (57, 6.6),
                              (58.2, 4.3), (59.2, 2.6), (59.7, 1.5), (60, 0.5)]))      # half beam @ deck


def H(x): return float(Hc(x))
def B(x): return float(Bc(x))
def W(x): return float(Wc(x))


def FL(x):
    t = min(max((x - 25.0) / 30.0, 0.0), 1.0)
    return 4.5 + 6.0 * t * t * (3 - 2 * t)


def section_half(x):
    h, b, w = H(x), B(x), W(x)
    hh = h - b
    wb = max(0.0, w - FL(x))
    r = min(4.5, 0.42 * hh, 0.75 * max(0.15, w - wb))
    r = max(r, 0.10)
    half = []
    for t in np.linspace(0, 1, 5):
        half.append((t * wb, b))
    for a in np.linspace(-np.pi / 2, 0, 9)[1:]:
        half.append((wb + r * np.cos(a), b + r + r * np.sin(a)))
    for t in np.linspace(0, 1, 5)[1:]:
        half.append((wb + r + t * (w - wb - r), b + r + t * (hh - r)))
    for t in np.linspace(0, 1, 9)[1:]:
        half.append((w * (1 - t), h))
    return half


def section_loop2d(x):
    half = section_half(x)
    return half + [(-p[0], p[1]) for p in half[-2:0:-1]]


# ---------------------------------------------------------------- build parts
print('building parts...')

# ---- hull (lofted stations, transom at x=0, spoon/forefoot bow to x=60)
xs = list(np.arange(0.0, 36.0, 2.0)) + list(np.arange(36.0, 50.0, 1.0)) \
     + list(np.arange(50.0, 59.5, 0.5)) + [59.6, 59.8, 60.0]
hull_secs = [resample_loop(np.array([[x, y, z] for y, z in section_loop2d(x)])) for x in xs]
hull = check(loft(hull_secs), 'hull')

# ---- interior cavity (inner hull, offset in by 1.5 mm), x 39 -> bow, tapered nose
cav_secs = []
for x in np.arange(37.5, 55.6, 1.1):
    poly = Polygon(section_loop2d(x))
    inner = poly.buffer(-1.5, join_style=1)
    if inner.is_empty or inner.area < 0.5:
        break
    pts = np.array(inner.exterior.coords)[:-1]
    cav_secs.append(resample_loop(np.column_stack([np.full(len(pts), x), pts])))
base = cav_secs[-1]
xc = base[0, 0]
yc, zc = base[:, 1].mean(), base[:, 2].mean()
for xx, s in [(56.0, 0.75), (56.5, 0.5), (57.0, 0.28), (57.3, 0.12), (57.45, 0.04)]:
    sec = base.copy()
    sec[:, 0] = xx
    sec[:, 1] = yc + s * (base[:, 1] - yc)
    sec[:, 2] = zc + s * (base[:, 2] - zc)
    cav_secs.append(sec)
cavity = check(loft(cav_secs), 'cavity')

# ---- deck opening (hold): lofted cutter following the deck slope so it only
#      removes the deck slab (never the hull side walls near the bow).
def ow_profile(x):
    r = 3.0
    xA0, xA1, xF0, xF1 = 38.9, 41.9, 51.0, 54.0
    wA, wF = 11.74, 8.34
    if x <= xA0:
        return wA - r
    if x < xA1:
        return (wA - r) + np.sqrt(max(0.0, r * r - (x - xA1) ** 2))
    if x <= xF0:
        t = (x - xA1) / (xF0 - xA1)
        return wA + t * (wF - wA)
    if x < xF1:
        return (wF - r) + np.sqrt(max(0.0, r * r - (x - xF0) ** 2))
    return wF - r

oxs = [38.9, 39.6, 40.3, 41.2, 41.9, 43.0, 45.0, 47.0, 49.0, 51.0,
       51.7, 52.4, 53.2, 54.0]
osecs = []
for x in oxs:
    owv = ow_profile(x)
    zb, zt = H(x) - 1.75, H(x) + 0.6
    osecs.append(np.array([[x, -owv, zb], [x, owv, zb], [x, owv, zt], [x, -owv, zt]]))
opening = check(loft(osecs), 'opening')

# ---- hawse hole through the stem (horizontal, along X)
hawse = cylinder(radius=1.4, height=6.0, sections=48)
hawse.apply_transform(rotation_matrix(np.pi / 2, [0, 1, 0]))
hawse.apply_translation([57.5, 0.0, 15.0])
check(hawse, 'hawse')

hull_h = bdiff(bdiff(bdiff(hull, cavity), opening), hawse)
check(hull_h, 'hull-hollow')

# ---- bridge / wheelhouse: rounded-rect walls + dome roof, one loft
BCX, BHL, BHW, BR = 19.5, 12.5, 12.0, 3.5
bsecs = [resample_loop(np.array([[x, y, z] for x, y in rr2d(BCX, 0, BHL, BHW, BR)]))
         for z in [9.0, 11.5, 14.0, 16.5, 19.0, 21.5, 24.0, 26.0, 28.0]]
for z in [29.0, 30.0, 31.0, 31.8, 32.3, 32.38]:
    s = np.sqrt(max(0.0, 1.0 - ((z - 28.0) / 4.4) ** 2))
    bsecs.append(resample_loop(np.array([[x, y, z]
                for x, y in rr2d(BCX, 0, BHL * s, BHW * s, max(0.12, BR * s))])))
bridge = check(loft(bsecs), 'bridge')

# ---- bridge interior cavity (inset 1.6 mm), floor at z=12, inner dome
ICHL, ICHW, ICR = BHL - 1.6, BHW - 1.6, 2.4
csecs = [resample_loop(np.array([[x, y, z] for x, y in rr2d(BCX, 0, ICHL, ICHW, ICR)]))
         for z in [12.0, 14.5, 17.0, 19.5, 22.0, 24.5, 26.6]]
for z in [27.4, 28.4, 29.4, 30.2, 30.8]:
    s = np.sqrt(max(0.0, 1.0 - ((z - 26.6) / 4.3) ** 2))
    csecs.append(resample_loop(np.array([[x, y, z]
                for x, y in rr2d(BCX, 0, ICHL * s, ICHW * s, max(0.10, ICR * s))])))
bcav = check(loft(csecs), 'bridge-cav')

# ---- window / doorway cut prisms
wins = []
for cx in (14.0, 24.85):                                   # two windows per side
    loop = rr2d(cx, 22.7, 3.4, 3.9, 2.0)
    wins.append(prism(loop, (0, 0, 0), (1, 0, 0), (0, 0, 1), (0, 1, 0), -13.5, 13.5))
for cy in (4.75, -4.75):                                  # two front windows
    loop = rr2d(cy, 22.7, 3.25, 3.9, 1.5)
    wins.append(prism(loop, (0, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0), 29.5, 33.5))
door = [(-4.5, 11.9), (4.5, 11.9), (4.5, 17.3)]
for a in np.linspace(0, np.pi, 25)[1:]:
    door.append((4.5 * np.cos(a), 17.3 + 4.5 * np.sin(a)))
doorway = prism(door, (0, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0), 5.0, 9.5)
for w in wins:
    check(w, 'window')
check(doorway, 'doorway')

bridge_h = bdiff(bdiff(bdiff(bridge, bcav), buni(wins)), doorway)
check(bridge_h, 'bridge-holl')

# ---- funnel / chimney with flared top and blind bore
prof = [(0.0, 11.4), (2.70, 11.4), (2.62, 20.0), (2.50, 30.0), (2.40, 40.0),
        (2.32, 44.0), (2.45, 45.2), (2.80, 46.3), (3.20, 47.3), (3.45, 47.85),
        (3.50, 48.0), (0.0, 48.0)]
funnel = check(lathe(prof), 'funnel')
funnel.apply_translation([35.5, 0.0, 0.0])
bore = cylinder(radius=1.6, height=36.3, sections=48)
bore.apply_translation([35.5, 0.0, 31.35])
check(bore, 'bore')
funnel_h = bdiff(funnel, bore)
check(funnel_h, 'funnel-holl')

# ---------------------------------------------------------------- assemble
print('assembling...')
final = buni([hull_h, bridge_h, funnel_h])
check(final, 'FINAL')

final.merge_vertices()
print('volume  = %.1f mm^3' % final.volume)
print('bounds  =', np.round(final.bounds, 2).tolist())
print('watertight =', final.is_watertight)
final.export(OUT)
print('saved', OUT)
