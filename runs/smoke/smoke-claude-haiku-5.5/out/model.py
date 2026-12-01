# Approximate 3DBenchy from primitives (mm). Hull = intersection of side and plan extrusions.
import numpy as np, trimesh
from trimesh.creation import extrude_polygon, box, cylinder
from trimesh.transformations import rotation_matrix

def xz_prism(pts, half_y):
    # polygon in (x,z), extruded symmetric along Y
    poly = extrude_polygon(__import__('shapely.geometry',fromlist=['Polygon']).Polygon(pts), 2*half_y)
    # extrude_polygon extrudes along +Z in polygon's XY plane; map (x,y)->(x,z), z->y
    T = np.array([[1,0,0,0],[0,0,1,0],[0,1,0,0],[0,0,0,1]],float)
    poly.apply_transform(T)
    poly.apply_translation([0,-half_y,0])
    return poly

def xy_prism(pts, h):
    from shapely.geometry import Polygon
    return extrude_polygon(Polygon(pts), h)

side = [(0,17),(0,10),(6,2),(14,0),(50,0),(58,8),(60,17)]
plan = [(0,-6),(3,-12),(12,-15.5),(40,-15.5),(52,-11),(60,0),(52,11),(40,15.5),(12,15.5),(3,12),(0,6)]

hull = xy_prism(plan, 20).intersection(xz_prism(side, 20))
# bow-to-stern fix: ensure watertight
bridge = box(extents=[16,22,10]); bridge.apply_translation([32,0,22])
roof = box(extents=[20,24,3]); roof.apply_translation([32,0,29.5])
chim = cylinder(radius=3.5, height=24); chim.apply_translation([20,0,29])
wheel = box(extents=[6,1,6]); wheel.apply_translation([4,0,22])  # small stern feature

parts = [hull, bridge, roof, chim]
out = parts[0]
for p in parts[1:]:
    out = trimesh.boolean.union([out, p], engine='manifold')
out.update_faces(out.nondegenerate_faces()); trimesh.repair.fix_normals(out)
out.export('/home/agent/out/benchy.stl')
print('watertight', out.is_watertight, 'bounds', out.bounds.round(2), 'vol', round(out.volume,1))
