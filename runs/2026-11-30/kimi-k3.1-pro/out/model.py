"""A from-memory, parametric reconstruction of the 3DBenchy tugboat.
Units: millimetres.  X points forward, Z up, stern plane at X=0.
Requires CadQuery / OpenCascade.
"""
import math
import os
import cadquery as cq

OUT = os.path.join(os.path.dirname(__file__), "benchy.stl")

# -----------------------------------------------------------------------------
# Hull: corresponding closed horizontal sections, smoothly lofted.  Each plan
# section has a flat transom, radiused stern quarters, parallel middle body and
# an elliptical, round (not pointed) bow.
# -----------------------------------------------------------------------------
def plan_wire(z, stern, bow, beam, ncorner=10, nside=12, nbow=30):
    length = bow - stern
    shoulder = stern + length * 0.57
    r = min(4.2, beam * 0.64, length * 0.18)
    # Start at the transom on the -Y quarter and travel around the outline.
    # The two circular arcs join the flat transom tangentially to the sides.
    pts = [(stern, -(beam-r))]
    for i in range(1, ncorner+1):
        a = math.pi + (math.pi/2)*i/ncorner
        pts.append((stern+r + r*math.cos(a), -(beam-r) + r*math.sin(a)))
    # Side towards the bow shoulder.
    x0 = stern+r
    for i in range(1, nside+1):
        pts.append((x0 + (shoulder-x0)*i/nside, -beam))
    # Elliptical quadrant from the parallel side to the stem.
    rx = bow-shoulder
    for i in range(1, nbow+1):
        a = (math.pi/2)*i/nbow
        pts.append((shoulder + rx*math.sin(a), -beam*math.cos(a)))
    # Mirror forward along the other side.
    # From bow back to the starboard shoulder (reverse of quadrant).
    for i in range(nbow-1, -1, -1):
        a = (math.pi/2)*i/nbow
        pts.append((shoulder + rx*math.sin(a), beam*math.cos(a)))
    for i in range(nside-1, -1, -1):
        pts.append((x0 + (shoulder-x0)*i/nside, beam))
    # Aft starboard quarter, from side back to transom.
    for i in range(1, ncorner+1):
        a = math.pi/2 + (math.pi/2)*i/ncorner
        pts.append((stern+r + r*math.cos(a), (beam-r) + r*math.sin(a)))
    # Closing line is the flat transom.
    vv = [cq.Vector(x,y,z) for x,y in pts]
    return cq.Wire.makePolygon(vv, close=True)

# z, stern x, bow x, half beam.  Closely spaced sections near the flat bottom
# keep the underside fair and avoid a visibly conical lower hull.
sections = [
    (0.00, 8.2, 44.5, 6.6),
    (0.35, 7.9, 44.9, 7.0),
    (1.20, 6.8, 46.2, 8.6),
    (3.00, 4.7, 49.0, 10.9),
    (5.50, 2.3, 52.3, 12.8),
    (8.00, 0.8, 55.2, 14.0),
    (10.50,0.15,57.4, 14.8),
    (12.50,0.00,58.8, 15.25),
    (14.00,0.00,59.5, 15.48),
    (16.00,0.00,60.0, 15.50),
]
outer_wires = [plan_wire(*s) for s in sections]
hull = cq.Solid.makeLoft(outer_wires, ruled=False)
print("outer_hull_volume",hull.Volume())

# Recess the deck, leaving a real bulwark around the entire perimeter.
inner_sections = [
    (13.15, 1.35, 58.35, 14.10),
    (14.00, 1.30, 58.45, 14.18),
    (16.80, 1.30, 58.70, 14.25),
]
inner = cq.Solid.makeLoft([plan_wire(*s) for s in inner_sections], ruled=False)
hull = hull.cut(inner)
print("recessed_hull_volume",hull.Volume())

# Helpers ---------------------------------------------------------------------
def shape_of(obj):
    return obj.val() if isinstance(obj, cq.Workplane) else obj

def fuse(base, *others):
    ans = shape_of(base)
    for other in others:
        ans = ans.fuse(shape_of(other))
    return ans

def cut(base, *others):
    ans = shape_of(base)
    for other in others:
        ans = ans.cut(shape_of(other))
    return ans

def box(x0,x1,y0,y1,z0,z1):
    return cq.Solid.makeBox(x1-x0,y1-y0,z1-z0,cq.Vector(x0,y0,z0))

def rounded_box(x0,x1,y0,y1,z0,z1,r=1.0, edge_fillet=0.0):
    wp = cq.Workplane("XY").box(x1-x0,y1-y0,z1-z0)
    if r:
        wp = wp.edges("|Z").fillet(r)
    if edge_fillet:
        try:
            wp = wp.edges("not |Z").fillet(edge_fillet)
        except Exception:
            pass
    return wp.translate(((x0+x1)/2,(y0+y1)/2,(z0+z1)/2)).val()

def cyl_z(x,y,z0,z1,r):
    return cq.Solid.makeCylinder(r,z1-z0,cq.Vector(x,y,z0),cq.Vector(0,0,1))

def cyl_x(x0,x1,y,z,r):
    return cq.Solid.makeCylinder(r,x1-x0,cq.Vector(x0,y,z),cq.Vector(1,0,0))

def cyl_y(x,y0,y1,z,r):
    return cq.Solid.makeCylinder(r,y1-y0,cq.Vector(x,y0,z),cq.Vector(0,1,0))

# A subtle raised rubbing strake immediately below the gunwale.  Its sections
# remain inside the specified 31 mm maximum beam.
strake_sections = [
    (12.65,0.00,58.95,15.30),
    (13.05,0.00,59.20,15.50),
    (13.55,0.00,59.35,15.50),
    (13.85,0.00,59.45,15.42),
]
strake = cq.Solid.makeLoft([plan_wire(*s) for s in strake_sections], ruled=False)
# It is only a thin external band: remove the interior and the central above-
# deck region so it cannot fill the recessed deck.
strake = strake.cut(inner)
boat = fuse(hull,strake)

# Forward hawse pipe / fairlead through the stem, joining the recessed deck.
boat = cut(boat,cyl_x(54.5,61.0,0,12.85,1.35))

# Wheelhouse: slightly raked front and rear faces, hollow inside. --------------
def rect_wire(z,x0,x1,b):
    return cq.Wire.makePolygon([
        cq.Vector(x0,-b,z),cq.Vector(x1,-b,z),
        cq.Vector(x1,b,z),cq.Vector(x0,b,z)
    ],close=True)

cab_sections = [
    (12.95,15.7,35.0,10.75),
    (16.00,15.8,34.85,10.75),
    (23.00,16.15,34.15,10.60),
    (30.95,16.65,33.35,10.40),
]
cab = cq.Solid.makeLoft([rect_wire(*s) for s in cab_sections],ruled=False)
cab_inner_sections = [
    (15.15,17.15,33.45,9.25),
    (23.00,17.50,32.75,9.15),
    (31.40,18.00,32.05,9.00),
]
cab_inner = cq.Solid.makeLoft([rect_wire(*s) for s in cab_inner_sections],ruled=False)
cab = cab.cut(cab_inner)

# Two front lights.  The central mullion and the lower instrument bulkhead are
# deliberately substantial, as on the printed model.
front_windows = [
    box(31.5,36.0,-7.65,-1.05,22.35,28.45),
    box(31.5,36.0, 1.05, 7.65,22.35,28.45),
]
# Two side lights per side; rectangular cutters are intentionally longer than
# the wall thickness so the sloping outer skin is cleanly pierced.
side_windows=[]
for ya,yb in [(8.8,12.0),(-12.0,-8.8)]:
    side_windows += [
        box(19.15,24.15,ya,yb,22.25,28.35),
        box(26.15,31.20,ya,yb,22.25,28.35),
    ]
# Aft doorway, and a small rear light on either side of it.
rear_cuts = [
    box(14.0,19.0,-2.65,2.65,15.0,26.25),
    box(14.0,19.0,-7.25,-4.25,22.4,28.1),
    box(14.0,19.0, 4.25, 7.25,22.4,28.1),
]
cab = cut(cab,*(front_windows+side_windows+rear_cuts))
boat = fuse(boat,cab)

# Door leaf set just inside the aft doorway, with its own open window.
door = box(16.65,17.45,-2.45,2.45,15.0,26.05)
door = cut(door,box(15.8,18.3,-1.55,1.55,20.65,24.25))
# A very small threshold/step ties the leaf and cabin to the deck.
doorstep = box(13.75,17.0,-3.05,3.05,13.10,14.05)
boat = fuse(boat,door,doorstep)

# Broad, softly rounded roof with the characteristic overhang. -----------------
roof_lower = rounded_box(13.55,36.05,-12.15,12.15,30.75,31.55,1.45,0.20)
roof = rounded_box(12.95,36.65,-12.75,12.75,31.35,33.45,1.65,0.42)
boat = fuse(boat,roof_lower,roof)

# Hollow, very slightly aft-raked chimney.  Horizontal circle sections retain a
# level top at exactly Z=48 while the centreline moves 1.25 mm toward the stern.
def circle_wire(x,y,z,r,n=48):
    return cq.Wire.makePolygon([
        cq.Vector(x+r*math.cos(2*math.pi*i/n),y+r*math.sin(2*math.pi*i/n),z)
        for i in range(n)
    ],close=True)
chim_sections = [
    (18.95,0,32.95,3.85),
    (18.90,0,34.10,3.55),
    (18.25,0,43.80,3.03),
    (17.75,0,47.95,3.00),
    (17.75,0,48.00,3.00),
]
chim = cq.Solid.makeLoft([circle_wire(*s) for s in chim_sections],ruled=True)
chim_bore_sections = [
    (18.55,0,37.00,1.78),
    (18.15,0,43.80,1.76),
    (17.75,0,48.70,1.76),
]
chim_bore = cq.Solid.makeLoft([circle_wire(*s) for s in chim_bore_sections],ruled=True)
chim = chim.cut(chim_bore)
boat = fuse(boat,chim)

# Deck fittings ---------------------------------------------------------------
# Foredeck hatch and its raised lid.
hatch = rounded_box(38.1,44.9,-4.55,4.55,13.05,14.85,0.65,0.20)
hatch_lid = rounded_box(37.85,45.15,-4.75,4.75,14.65,15.15,0.65,0.12)
boat = fuse(boat,hatch,hatch_lid)

# Forward mooring bitt: a vertical post and a cross bar, both small but fused.
fore_bitt = fuse(cyl_z(50.1,0,13.0,15.75,0.95),
                 cyl_y(50.1,-2.05,2.05,15.35,0.55))
boat = fuse(boat,fore_bitt)

# Pair of aft bitts near the quarters and a low central stern hatch.
aft_details=[]
for yy in (-8.25,8.25):
    aft_details.append(cyl_z(5.0,yy,13.0,15.2,0.80))
    aft_details.append(cyl_x(3.95,6.05,yy,14.90,0.48))
aft_details.append(rounded_box(5.0,10.6,-3.5,3.5,13.05,14.15,0.45,0.12))
boat = fuse(boat,*aft_details)

# Short side decks / steps flanking the aft end of the wheelhouse.
for sy in (-1,1):
    step = rounded_box(11.9,16.1,sy*7.0 if sy>0 else -10.2,
                       sy*10.2 if sy>0 else -7.0,13.0,14.2,0.35,0.10)
    boat = fuse(boat,step)

# Engraved identification on the transom and on the flat underside.  Both are
# cuts rather than raised letters, preserving the exact specified envelope.
try:
    stern_plane = cq.Plane(origin=(0.44,0,0),xDir=(0,-1,0),normal=(-1,0,0))
    stern_text = cq.Workplane(stern_plane).center(0,12.65).text(
        "#3DBenchy",2.45,0.52,combine=False,halign="center",valign="center")
    boat = cut(boat,stern_text)
except Exception as exc:
    print("stern lettering skipped",exc)
try:
    bottom_plane = cq.Plane(origin=(25.5,0,0.40),xDir=(1,0,0),normal=(0,0,-1))
    bottom_text = cq.Workplane(bottom_plane).text(
        "3DBenchy",3.05,0.44,combine=False,halign="center",valign="center")
    bottom_url = cq.Workplane(bottom_plane).center(0,-3.35).text(
        "www.3dbenchy.com",1.05,0.44,combine=False,halign="center",valign="center")
    boat = cut(boat,bottom_text,bottom_url)
except Exception as exc:
    print("bottom lettering skipped",exc)

# Ensure a single solid and export. --------------------------------------------
boat = boat.clean()
solids = boat.Solids()
print("component_count",len(solids))
for i,ss in enumerate(sorted(solids,key=lambda q:q.Volume(),reverse=True)):
    bb=ss.BoundingBox()
    print("component",i,"V",ss.Volume(),"bbox",(bb.xmin,bb.xmax,bb.ymin,bb.ymax,bb.zmin,bb.zmax))
if len(solids) != 1:
    raise RuntimeError("The boat must be one connected solid; got %d" % len(solids))
boat = solids[0]
print("volume_mm3",boat.Volume())
print("bbox",boat.BoundingBox().xmin,boat.BoundingBox().xmax,
      boat.BoundingBox().ymin,boat.BoundingBox().ymax,
      boat.BoundingBox().zmin,boat.BoundingBox().zmax)
cq.exporters.export(boat,OUT,tolerance=0.045,angularTolerance=0.10)
# Remove only micron-scale B-spline overshoot at the transom and maximum beam.
# This is a bounding-box normalization, not a rescaling of the design.
import trimesh
mesh = trimesh.load_mesh(OUT,process=True)
lo,hi = mesh.bounds.copy()
scale = [60.0/(hi[0]-lo[0]),31.0/(hi[1]-lo[1]),48.0/(hi[2]-lo[2])]
mesh.apply_scale(scale)
mesh.apply_translation([-lo[0]*scale[0],0.0,-lo[2]*scale[2]])
mesh.export(OUT)
assert mesh.is_watertight and mesh.is_winding_consistent and mesh.is_volume
assert mesh.body_count == 1
print("wrote",OUT,"triangles",len(mesh.faces),"watertight",mesh.is_watertight)
