#!/usr/bin/env python3
"""Parametric, from-scratch model of the 60 mm 3DBenchy tugboat.
X points forward; millimetres. Requires numpy, scipy, shapely, trimesh,
and manifold3d. All the curved shapes are polygonised before solid booleans.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator
from shapely.geometry import Polygon, box
from shapely.geometry.polygon import orient
import manifold3d as md
import trimesh
from pathlib import Path

OUT = Path(__file__).parent / 'benchy.stl'

# A couple of small adapters keep the solid construction below readable.
def solid_mesh(verts, faces):
    mesh = trimesh.Trimesh(vertices=np.array(verts), faces=np.array(faces), process=False)
    mesh.fix_normals()
    if not mesh.is_watertight:
        raise RuntimeError('loft surface is not closed')
    mm = md.Manifold(md.Mesh(np.asarray(mesh.vertices, dtype=np.float32),
                             np.asarray(mesh.faces, dtype=np.uint32)))
    if mm.is_empty():
        raise RuntimeError('bad loft: ' + str(mm.status()))
    return mm

def prism_polygon(coords, height, z=0):
    p = Polygon(coords)
    if not p.is_valid: p = p.buffer(0)
    p = orient(p, sign=1)
    cs = md.CrossSection([np.asarray(p.exterior.coords[:-1])])
    return cs.extrude(height).translate((0,0,z))

def cuboid(x0,x1,y0,y1,z0,z1):
    return md.Manifold.cube((x1-x0,y1-y0,z1-z0)).translate((x0,y0,z0))

def cylinder_z(x,y,z0,z1,r,n=64):
    return md.Manifold.cylinder(z1-z0,r,circular_segments=n).translate((x,y,z0))

# Build a soft chined hull.  Each station gives the beam at the gunwale,
# the height of the gunwale, and the height of the centreline of the keel.
# A quarter-elliptical section creates a round bilge with a small printable
# flat on the bottom.  PCHIP prevents overshoots at the very fine bow.
stations = np.array([
#    x,  half beam, sheer, keel
 [ 0.0, 5.6,16.75,7.8],
 [ 0.6, 7.1,16.72,7.1],
 [ 1.5, 8.8,16.67,6.1],
 [ 3.0,10.8,16.60,4.4],
 [ 5.0,12.55,16.50,2.3],
 [ 7.5,14.05,16.38,0.45],
 [ 9.0,14.6,16.30,0.0],
 [13.0,15.30,16.20,0.0],
 [18.0,15.50,16.10,0.0],
 [24.0,15.20,16.00,0.0],
 [30.0,14.45,15.95,0.0],
 [35.0,13.30,16.00,0.0],
 [38.0,12.30,16.08,0.16],
 [41.0,11.20,16.23,0.70],
 [44.0,10.00,16.48,1.65],
 [47.0, 8.65,16.82,3.10],
 [50.0, 7.05,17.28,5.35],
 [53.0, 5.40,17.85,8.35],
 [56.0, 3.35,18.55,11.85],
 [58.0, 1.85,19.15,15.10],
 [59.5, 0.55,19.70,18.10],
 [60.0, 0.08,19.92,19.55],
])
beams, sheers, keels = [PchipInterpolator(stations[:,0], stations[:,j]) for j in (1,2,3)]
xs = np.linspace(0,60,181)
arc = np.linspace(0,np.pi/2,22)
ring_count=2*len(arc)
verts=[]
for x in xs:
    w=float(beams(x)); top=float(sheers(x)); bot=float(keels(x))
    # Keep just a narrow flat at the bottom, and let it narrow at the ends.
    flat=max(0.035, w*0.30)
    def section(theta):
        return flat+(w-flat)*np.sin(theta), bot+(top-bot)*(1-np.cos(theta))
    # clockwise as seen looking from forward, before normal fixing
    for theta in arc:
        y,z=section(theta); verts.append((x,y,z))
    for theta in arc[::-1]:
        y,z=section(theta); verts.append((x,-y,z))
faces=[]
for i in range(len(xs)-1):
    for j in range(ring_count):
        k=(j+1)%ring_count
        a=i*ring_count+j; b=i*ring_count+k
        c=(i+1)*ring_count+k; d=(i+1)*ring_count+j
        faces.extend([(a,b,c),(a,c,d)])
# Close the two end sections with a centre fan.
for i in (0,len(xs)-1):
    x=xs[i]; b=float(keels(x)); t=float(sheers(x))
    center=len(verts); verts.append((x,0,(b+t)/2))
    for j in range(ring_count):
        a=i*ring_count+j; bidx=i*ring_count+(j+1)%ring_count
        faces.append((center,bidx,a) if i==0 else (center,a,bidx))
hull=solid_mesh(verts,faces)
print('hull', hull.status(), 'volume',round(hull.volume(),1))

outer_hull = hull
# Hollow the inside to a lower, gently rounded well floor.  The sides of the
# cutter track the outside hull, leaving about 1.6 mm of side wall.
# Above the sheer the cutter extends upward, hence an open cockpit.
cx=np.linspace(1.45,56.0,170)
cv=[]
steps=34
for x in cx:
    w=float(beams(x)); top=float(sheers(x)); bot=float(keels(x)); flat=max(.035,w*.30)
    floor=max(10.2, bot+1.65)
    def outer_width(z):
        t=np.clip((z-bot)/(top-bot),0,1)
        return flat+(w-flat)*np.sqrt(max(0,1-(1-t)**2))
    zs=np.linspace(floor,26,steps)
    for z in zs:
        cv.append((x,max(.02,outer_width(z)-1.60),z))
    for z in zs[::-1]:
        cv.append((x,-max(.02,outer_width(z)-1.60),z))
cring=steps*2
cf=[]
for i in range(len(cx)-1):
    for j in range(cring):
        k=(j+1)%cring; a=i*cring+j; b=i*cring+k; c=(i+1)*cring+k; d=(i+1)*cring+j
        cf.extend([(a,b,c),(a,c,d)])
for i in (0,len(cx)-1):
    x=cx[i]; floor=max(10.2,float(keels(x))+1.65)
    center=len(cv); cv.append((x,0,(floor+26)/2))
    for j in range(cring):
        a=i*cring+j; b=i*cring+(j+1)%cring
        cf.append((center,b,a) if i==0 else (center,a,b))
pocket=solid_mesh(cv,cf)
hull=hull-pocket
# Solid side decks at the foot of the wheelhouse, leaving a slight raised
# bulwark at either side and separate wells at the bow and the stern.
for a,b in ((-20,-9.3),(9.3,20)):
    hull=hull+(outer_hull ^ cuboid(13.8,35.8,a,b,7.9,14.7))

# Cabin/wheelhouse, four thin walls on the deck. Arches are real through
# openings, rather than surface markings.
# A rounded-rectangle tube, leaving a 1.75 mm wall around the cabin.
rounded=box(13.8,-9.5,35.8,9.5).buffer(-0.65,join_style='round').buffer(0.65,quad_segs=12,join_style='round')
cabin=prism_polygon(list(rounded.exterior.coords[:-1]),27.85,8.0)
cabin=cabin-cuboid(15.55,34.05,-7.75,7.75,7.9,36.0)

def arch_points(center,width,bottom,spring, segments=36):
    r=width/2
    pts=[(center-r,bottom),(center+r,bottom),(center+r,spring)]
    pts += [(center+r*np.cos(t), spring+r*np.sin(t)) for t in np.linspace(0,np.pi,segments+1)[1:]]
    return pts

def side_arch(center,width,bottom,spring):
    # Local polygon is (x,z); rotating +90 degrees about X extrudes toward -Y.
    p=prism_polygon(arch_points(center,width,bottom,spring),30)
    return p.rotate((90,0,0)).translate((0,15,0))

def cross_arch(center,width,bottom,spring,xstart,xend):
    # local (u,v,h) --> global (h,u,v), with determinant +1.
    p=prism_polygon(arch_points(center,width,bottom,spring),xend-xstart)
    return p.transform(np.array([[0,0,1,xstart],[1,0,0,0],[0,1,0,0]],dtype=float))

# Large matching port and starboard side windows.
cabin=cabin-side_arch(24.8,16.3,18.0,24.8)
# Two narrower front windows in the bow-facing wall.
for yy in (-4.1,4.1):
    cabin=cabin-cross_arch(yy,6.0,18.1,28.2,33.8,36.2)
# The rear doorway has a broad, gently radiused lintel. Unlike the large
# semicircular side windows it also provides a horizontal bridge to print.
def rear_door(width,bottom,top,r,xstart,xend):
    l=-width/2; right=width/2
    p=[(l,bottom),(right,bottom),(right,top-r)]
    p.extend([(right-r+r*np.cos(t),top-r+r*np.sin(t)) for t in np.linspace(0,np.pi/2,13)[1:]])
    p.append((l+r,top))
    p.extend([(l+r+r*np.cos(t),top-r+r*np.sin(t)) for t in np.linspace(np.pi/2,np.pi,13)[1:]])
    solid=prism_polygon(p,xend-xstart)
    return solid.transform(np.array([[0,0,1,xstart],[1,0,0,0],[0,1,0,0]],float))
cabin=cabin-rear_door(10.6,8.1,32.3,1.65,13.4,15.8)

# Very slightly cambered overhanging roof, with quarter-round plan corners.
# This is a lofted skin rather than a flat slab, so its top prints as a
# gentle roof curve while preserving the benchmark's straight eaves.
roof_min,roof_max=12.3,37.3
roof_hw,corner=10.5,1.65
roof_x=np.linspace(roof_min,roof_max,85)
roof_v=np.linspace(-1,1,31)
rv=[]
for x in roof_x:
    d=min(x-roof_min,roof_max-x)
    width=roof_hw if d>=corner else roof_hw-corner+np.sqrt(max(0,corner**2-(corner-d)**2))
    for surface in (0,1):
        for v in roof_v:
            y=width*v
            z=(35.20 if surface==0 else 37.00)-0.60*(y/roof_hw)**2
            rv.append((x,y,z))
ny=len(roof_v); stride=2*ny; rf=[]
for i in range(len(roof_x)-1):
    for j in range(ny-1):
        a=i*stride+j; b=(i+1)*stride+j
        rf.extend([(a,b+1,b),(a,a+1,b+1)])
        a=i*stride+ny+j; b=(i+1)*stride+ny+j
        rf.extend([(a,b,b+1),(a,b+1,a+1)])
    # two eaves
    for j in (0,ny-1):
        a=i*stride+j; b=(i+1)*stride+j
        if j==0:
            rf.extend([(a,b,b+ny),(a,b+ny,a+ny)])
        else:
            rf.extend([(a,b+ny,b),(a,a+ny,b+ny)])
for i in (0,len(roof_x)-1):
    for j in range(ny-1):
        a=i*stride+j
        if i==0:
            rf.extend([(a,a+ny+1,a+1),(a,a+ny,a+ny+1)])
        else:
            rf.extend([(a,a+1,a+ny+1),(a,a+ny+1,a+ny)])
roof=solid_mesh(rv,rf)

# Round open funnel on the roof; the bore stops just at roof level.
funnel=cylinder_z(30.1,0,35.9,48.0,3.5)-cylinder_z(30.1,0,35.8,48.2,1.5)

boat=hull+cabin+roof+funnel
# Square hollow cargo box in the after deck; it is open at the top.
boxout=cuboid(2.2,14.1,-5.4,5.4,8.0,17.5)
boxvoid=cuboid(3.35,12.95,-4.25,4.25,9.4,17.8)
boat=boat+(boxout-boxvoid)
# Short raised mooring post with a small vertical socket on the forward deck.
post=cuboid(41.6,45.2,-2.7,2.7,8.0,17.8)
post=post-cylinder_z(43.4,0,15.2,18.1,1.05,48)
boat=boat+post
# A transverse 4 mm hawse hole through the two sides of the bow.
hawse=cylinder_z(0,0,0,30,2.0).rotate((90,0,0)).translate((51.4,15,14.0))
boat=boat-hawse


# Very shallow identifying inscriptions: the small name on the transom and
# the maker's mark on the flat underside.  They are cut into, not stuck on,
# the hull so the extrema and contact plane remain the nominal dimensions.
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
font=FontProperties(family='DejaVu Sans',weight='bold')
def text_section(label, size, mirror=False):
    path=TextPath((0,0),label,size=size,prop=font)
    polygons=path.to_polygons()
    lo=min(a[:,0].min() for a in polygons)
    hi=max(a[:,0].max() for a in polygons)
    contours=[]
    for a in polygons:
        p=a.copy()
        p[:,0]-=(lo+hi)/2
        if mirror: p[:,0]*=-1
        contours.append(p)
    return md.CrossSection(contours,md.FillRule.EvenOdd)

# At the aft transom, viewed looking forward: local x to -Y, y to Z.
sternletters=text_section('3DBenchy',1.55,True).extrude(.23)
sternletters=sternletters.transform(np.array([[0,0,1,-.01],[1,0,0,0],[0,1,0,12.7]],float))
boat=boat-sternletters
# Underneath, two shallow lines in the printable flat keel.
bottom1=text_section('3DBenchy',2.05).extrude(.22).translate((22.0,0.55,-.01))
bottom2=text_section('CC BY-ND',.90).extrude(.22).translate((22.0,-2.0,-.01))
boat=boat-bottom1-bottom2

print('final',boat.status(),'components',len(boat.decompose()),'volume',round(boat.volume(),1),'triangles',boat.num_tri())
mesh=boat.to_mesh()
tm=trimesh.Trimesh(vertices=np.asarray(mesh.vert_properties)[:,:3], faces=np.asarray(mesh.tri_verts), process=True)
print('mesh watertight',tm.is_watertight,'bounds',tm.bounds, 'volume',tm.volume)
OUT.parent.mkdir(parents=True,exist_ok=True)
tm.export(OUT)
print('wrote',OUT)
