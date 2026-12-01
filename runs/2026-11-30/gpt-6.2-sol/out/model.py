#!/usr/bin/env python3
"""A from-scratch model of the 60 mm benchmark boat.

All layout coordinates are in mm. X runs aft to fore; the baseline is Z=0.
The hull is lofted from a spline sheer, with separately controlled stem,
transom, and bilge flare. The decks, cabin, and fittings are solid CSG.
Run: python /home/agent/out/model.py [output.stl]
"""
from pathlib import Path
import sys
import io
import math
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
import manifold3d as m
import trimesh


LENGTH, BEAM, HEIGHT = 60.0, 31.0, 48.0
AFT_DECK, FORE_DECK, DECK_STEP = 8.66, 15.58, 39.20
CABIN_FLOOR = 9.62
AFT_WALL, FRONT_WALL, HALF_HOUSE = 20.53, 40.29, 9.33
ROOF_HIGH, ROOF_ANGLE = 43.0, 5.5
STACK_X = 29.72


def loft(rings, sheer_cap=False):
    """Facetted, closed solid from corresponding counterclockwise sections."""
    r = np.ascontiguousarray(rings, dtype=np.float64)
    nz, n, _ = r.shape
    v = r.reshape(-1, 3)
    j = np.arange(n)
    k = (j + 1) % n
    f = []
    for l in range(nz-1):
        a, b, c, d = l*n+j, l*n+k, (l+1)*n+k, (l+1)*n+j
        f += [np.column_stack((a, b, c)), np.column_stack((a, c, d))]
    f.append(np.column_stack((np.full(n, len(v)), k, j)))
    v = np.vstack((v, r[0].mean(axis=0)))
    a = (nz-1)*n
    if sheer_cap:
        # A ruled deck blank, before the wells are milled into it. The
        # corresponding points on either side have the same X and Z.
        t = []
        for i in range(n//2):
            q = [a+i, a+i+1, a+(-i-1)%n, a+(-i)%n]
            q = list(dict.fromkeys(q))
            t.extend((q[0], q[jj], q[jj+1]) for jj in range(1, len(q)-1))
        f.append(np.array(t))
    else:
        f.append(np.column_stack((np.full(n, len(v)), a+j, a+k)))
        v = np.vstack((v, r[-1].mean(axis=0)))
    solid = m.Manifold(m.Mesh64(v, np.ascontiguousarray(np.vstack(f), dtype=np.uint64)))
    if solid.status() != m.Error.NoError or solid.is_empty():
        raise RuntimeError(f"Invalid loft: {solid.status()}")
    return solid


def xy_ring(xy, z):
    return np.column_stack((xy, np.broadcast_to(z, len(xy))))


def box(x0, x1, y0, y1, z0, z1):
    return m.Manifold.cube((x1-x0, y1-y0, z1-z0)).translate((x0, y0, z0))


def mirror_plan(half):
    # Half plan runs stern to bow on positive Y. Make a CCW full wire.
    return np.vstack((half * [1., -1.], half[-2:0:-1]))


# Design waterline at the upper edge; first and last points are the poles.
SHEER_PLAN = np.array([
    (0.00, 0.00), (0.15, 2.80), (0.58, 5.62), (1.54, 8.13),
    (3.30, 10.48), (5.84, 12.20), (9.43, 13.61), (13.80, 14.63),
    (19.85, 15.27), (25.80, 15.48), (31.00, 15.50), (36.35, 15.22),
    (41.56, 14.34), (46.55, 12.68), (50.53, 10.37), (53.96, 7.77),
    (56.80, 5.02), (58.87, 2.68), (59.77, 1.04), (60.00, 0.00),
])
_s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(SHEER_PLAN, axis=0), axis=1))]
_spline = CubicSpline(_s, SHEER_PLAN, bc_type=((1, (0., 1.)), (1, (0., -1.))))
_half = _spline(np.unique(np.r_[np.linspace(0, _s[-1], 183), _s]))
_half[0], _half[-1] = SHEER_PLAN[0], SHEER_PLAN[-1]
_half[:, 1] *= (BEAM/2)/_half[:, 1].max()
PLAN = mirror_plan(_half)
SHEER = PchipInterpolator([0., 7., 17., 28., 39., 49., 55., 60.],
                         [13.96, 13.77, 13.69, 14.01, 15.25, 16.62, 17.80, 19.27])
RIM_Z = SHEER(PLAN[:, 0])


def hull_xy(t):
    """At a local fraction of moulded depth, evaluated on all the stations."""
    x, y = PLAN.T
    a = x/LENGTH
    end_inset = 5.65*(1-t)**2.03
    stem_inset = 14.75*(0.554*(1-t) + 0.446*(1-t)**2.27)
    b0 = 0.570 - 0.149*np.clip((x-31.)/29., 0., 1.)**1.35
    flare = 1-(1-b0)*(1-t)**2.25
    return np.column_stack((x + (1-a)*end_inset - a*stem_inset, y*flare))


def inner_hull(z):
    xy = hull_xy(np.minimum(z/RIM_Z, 1.))
    x = xy[:, 0]
    a = (x-x[0])/(x[len(x)//2]-x[0])
    # Rising inner face of the bulwark. It converges more gently at the stem
    # than the outer surface, leaving enough material for the hawse hole.
    x = x + 1.46*(1-a) - 2.32*a
    return np.column_stack((x, xy[:, 1]*0.900))


def make_hull():
    solid = loft([xy_ring(hull_xy(t), t*RIM_Z) for t in np.linspace(0., 1., 77)],
                 sheer_cap=True)
    zs = np.unique(np.r_[np.linspace(AFT_DECK, 20.5, 49), FORE_DECK, 24.0])
    rings = [xy_ring(inner_hull(z), z) for z in zs]
    well = loft(rings)
    aft = well ^ box(-2., DECK_STEP, -20., 20., 5., 25.)
    fore = well ^ box(DECK_STEP, 63., -20., 20., FORE_DECK, 25.)
    solid = solid - (aft+fore)
    hawse = m.Manifold.cylinder(40, 2., circular_segments=128, center=True)
    hawse = hawse.rotate((90,0,0)).translate((52.64, 0, 13.25))
    return solid - hawse


def cubic(a, b, c, d, n):
    t = np.linspace(0, 1, n)[:, None]
    a,b,c,d = map(np.asarray, (a,b,c,d))
    return (1-t)**3*a + 3*(1-t)**2*t*b + 3*(1-t)*t*t*c + t**3*d


def offset_wire(p, offset):
    """Parallel curves of discretized, tangent-continuous convex outlines."""
    e = np.roll(p, -1, axis=0) - p
    e /= np.linalg.norm(e, axis=1)[:, None]
    n = e[:,[1,0]] * [1,-1]
    prev = np.roll(n, 1, axis=0)
    normal = (n+prev)/(1+np.sum(n*prev, axis=1)[:,None])
    return p + offset*normal


def cabin_plan():
    rad = 1.24
    th = np.linspace(np.pi, np.pi/2, 19)
    arc = np.column_stack((AFT_WALL+rad+rad*np.cos(th),
                           HALF_HOUSE-rad+rad*np.sin(th)))
    front = cubic((35.72, HALF_HOUSE), (39.06, HALF_HOUSE),
                  (FRONT_WALL, 7.75), (FRONT_WALL, 0.), 46)
    return mirror_plan(np.vstack(([AFT_WALL, 0.], arc, front)))


HOUSE = cabin_plan()
ROOF_EAVE = 1.62
ROOF_R_TOP, ROOF_R_BOTTOM = 1.04, 0.42
ROOF_THICK = 2.53
_SLOPE = math.tan(math.radians(ROOF_ANGLE))
_ROOF_CREST_X = FRONT_WALL+ROOF_EAVE-ROOF_R_TOP
_ROOF_ROUND_ADJ = ROOF_R_TOP*(math.sqrt(1+_SLOPE**2)-1)


def roof_z(x):
    return ROOF_HIGH + _SLOPE*(x-_ROOF_CREST_X) - _ROOF_ROUND_ADJ


def make_house():
    outer = HOUSE
    # Use an actual parallel inner wall. The fore end of the wall has broad
    # shoulders so offset the front curve via its shape rather than a scale.
    # The back corners on the inside are smaller but still radiused.
    inner = cabin_inner()
    def foot(p):
        q = p.copy()
        q[:,0] += 0.53*np.clip((q[:,0]-AFT_WALL)/(FRONT_WALL-AFT_WALL),0,1)**2
        return q
    wall = loft([xy_ring(foot(outer), AFT_DECK-.23),
                 xy_ring(outer, roof_z(outer[:,0])-ROOF_THICK+.315)])
    cavity = loft([xy_ring(foot(inner), CABIN_FLOOR),
                   xy_ring(inner, roof_z(inner[:,0])-ROOF_THICK+.5)])
    wall -= cavity

    # Single, rectangular forward bridge light; one round aft light.
    front = box(37., 45., -5.25, 5.25, 26.15, 35.65)
    aft = m.Manifold.cylinder(8.0, 4.5, circular_segments=144).rotate((0,90,0))
    aft = aft.translate((15., 0., 31.15))

    # Pair of semicircular-headed companionway openings. Profile in X/Z,
    # extruded across both sides of the wheelhouse.
    mid, r, spring, sill = 29.70, 4.70, 31.17, 14.37
    a = np.linspace(0, np.pi, 97)
    p = np.vstack(([(mid-r,sill), (mid+r,sill)],
                   np.column_stack((mid+r*np.cos(a), spring+r*np.sin(a)))))
    doors = m.CrossSection([p]).extrude(28.).rotate((90,0,0)).translate((0,14,0))
    return wall - (front + aft + doors)


def cabin_inner():
    # 1.55 mm nominal wall, with a small radius in the inside back corners.
    w, back, rad = HALF_HOUSE-1.55, AFT_WALL+1.55, .43
    th = np.linspace(np.pi, np.pi/2, 11)
    arc = np.column_stack((back+rad+rad*np.cos(th), w-rad+rad*np.sin(th)))
    front = cubic((35.54,w), (38.13,w),
                  (FRONT_WALL-1.55, 6.61), (FRONT_WALL-1.55, 0.), 41)
    return mirror_plan(np.vstack(([back, 0.], arc, front)))


def make_roof():
    shape = []
    for a in np.linspace(-math.pi/2,0,14):
        rb = ROOF_R_BOTTOM
        p = offset_wire(HOUSE, ROOF_EAVE-rb+rb*math.cos(a))
        shape.append(xy_ring(p, roof_z(p[:,0])-ROOF_THICK+rb+rb*math.sin(a)))
    for a in np.linspace(0,math.pi/2,18):
        rt = ROOF_R_TOP
        p = offset_wire(HOUSE, ROOF_EAVE-rt+rt*math.cos(a))
        shape.append(xy_ring(p, roof_z(p[:,0])-rt+rt*math.sin(a)))
    return loft(shape)


def make_stack():
    # The stack is upright on the sloping coachroof and has a blind bore.
    ang = np.arange(160)*2*np.pi/160
    unit = np.column_stack((np.cos(ang), np.sin(ang)))
    p = unit*3.82 + [STACK_X, 0]
    rs = [xy_ring(p, roof_z(p[:,0])-.44)]
    for a in np.linspace(-math.pi/2,-math.pi,14):
        p = unit*(3.82+.32*math.cos(a)) + [STACK_X, 0]
        rs.append(xy_ring(p, roof_z(p[:,0])+.32+.32*math.sin(a)))
    for a in np.linspace(0,math.pi/2,8):
        p = unit*(3.43+.07*math.cos(a)) + [STACK_X, 0]
        rs.append(xy_ring(p, HEIGHT-.07+.07*math.sin(a)))
    outer = loft(rs)
    bore = m.Manifold.cylinder(8.15, 1.50, circular_segments=128)
    return outer - bore.translate((STACK_X,0,41.35))


def rounded_rect(cx, cy, width, depth, rad, quarter_samples=15):
    xy = []
    for k, (u,v) in enumerate(((1,1),(-1,1),(-1,-1),(1,-1))):
        a = (k + np.linspace(0.,1.,quarter_samples))*np.pi/2
        xy.append(np.column_stack((cx+u*(width/2-rad)+rad*np.cos(a),
                                   cy+v*(depth/2-rad)+rad*np.sin(a))))
    return np.vstack(xy)


def make_box():
    cx, w, d, cr = 10.66, 13.15, 14.33, .51
    top, rr = 13.78, .21
    rings = [xy_ring(rounded_rect(cx,0,w,d,cr), AFT_DECK-.22)]
    for a in np.linspace(0, math.pi/2, 12):
        q = rr*(1-math.cos(a))
        rings.append(xy_ring(rounded_rect(cx,0,w-2*q,d-2*q,cr-q),
                             top-rr+rr*math.sin(a)))
    sol = loft(rings)
    inside = rounded_rect(cx,0,10.81,12.0,.14)
    return sol - m.CrossSection([inside]).extrude(2.4).translate((0,0,top-2.0))


def text_profile(text, width, height, font_name='LiberationSans-Bold.ttf'):
    """Read only a system font for the small moulded-in identification marks."""
    from fontTools.ttLib import TTFont
    from fontTools.pens.basePen import BasePen
    path = Path('/usr/share/fonts/truetype/liberation') / font_name
    if not path.exists():
        path = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf')
    font = TTFont(path)
    gs = font.getGlyphSet()
    cmap = font.getBestCmap()

    class PolyPen(BasePen):
        def __init__(self):
            super().__init__(gs)
            self.paths = []
        def _moveTo(self,p):
            self.current = [p]
        def _lineTo(self,p):
            self.current.append(p)
        def _curveToOne(self,p,q,r):
            self.current.extend(cubic(self._getCurrentPoint(),p,q,r,13)[1:])
        def _qCurveToOne(self,p,q):
            a,b,c = map(np.array,(self._getCurrentPoint(),p,q))
            t = np.linspace(0,1,10)[1:,None]
            self.current.extend((1-t)**2*a+2*(1-t)*t*b+t*t*c)
        def _closePath(self):
            self.paths.append(np.asarray(self.current))
        def _endPath(self):
            self._closePath()
    allpaths = []
    dig = 0
    for c in text:
        pen = PolyPen()
        glyph = gs[cmap[ord(c)]]
        glyph.draw(pen)
        allpaths.extend(p+[dig, 0.] for p in pen.paths)
        dig += glyph.width
    cloud = np.concatenate(allpaths)
    mi, ma = np.min(cloud,axis=0), np.max(cloud,axis=0)
    return m.CrossSection([(p-.5*(mi+ma))*np.array([width,height])/(ma-mi)
                           for p in allpaths], m.FillRule.EvenOdd)


def stern_x(y, z):
    t = np.minimum(z/RIM_Z, 1.)
    q = hull_xy(t)
    p = np.vstack((q[0], q[len(PLAN)//2:][::-1]))
    k = np.argmax(p[:,1])
    return np.interp(abs(y), p[:k+1,1], p[:k+1,0])


def add_marks(boat):
    bottom = text_profile('CT3D.xyz', 24.4, 4.16).extrude(.62)
    bottom = bottom.mirror((0,1,0)).translate((24.45,0.,-.32))
    boat -= bottom
    legend = text_profile('#3DBenchy', 10.4, 1.45, 'LiberationSansNarrow-Bold.ttf').extrude(.185)
    # Wrap the .1 mm raised characters onto the curved transom. Use a
    # right-handed coordinate change (right when seen from aft is -Y).
    def place(p):
        u, v, w = p
        y, z = -u, 11.54+v
        return (stern_x(y,z)+.0875-w, y, z)
    return boat + legend.warp(place)


def build():
    boat = m.Manifold.batch_boolean([make_hull(), make_house(), make_roof(),
                                     make_stack(), make_box()], m.OpType.Add)
    boat = add_marks(boat)
    return boat


def main():
    path = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('benchy.stl')
    boat = build().simplify(0.003)
    assert boat.status() == m.Error.NoError, boat.status()
    assert len(boat.decompose()) == 1, 'Boat must be one solid'
    mesh = boat.to_mesh64()
    stl = trimesh.Trimesh(vertices=mesh.vert_properties[:,:3], faces=mesh.tri_verts,
                         process=False)
    data = stl.export(file_type='stl')
    # Validate after STL float conversion and vertex welding, before saving.
    check = trimesh.load_mesh(io.BytesIO(data), file_type='stl')
    assert check.is_volume and len(check.split()) == 1, 'Invalid mesh export'
    assert np.allclose(check.bounds, [[0.,-BEAM/2,0.],[LENGTH,BEAM/2,HEIGHT]],
                       rtol=0., atol=0.0001), check.bounds
    path.write_bytes(data)
    print(f'{path}: {len(check.faces)} faces, {check.volume:.2f} mm^3')
    print('Bounds (mm):', check.bounds.tolist())


if __name__ == '__main__':
    main()
