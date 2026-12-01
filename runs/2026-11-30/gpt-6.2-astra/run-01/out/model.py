"""Parametric 3DBenchy reconstruction, in millimetres.

Run `python model.py` to write benchy.stl next to this source. The stem
points in +X, the centerplane is Y=0, and the waterlines are parallel to XY.

Both sides of the hull are faired from waterline curves. The sheer turns
inboard around a little rail and returns down to the deck; the inside of the
bulwark follows the outside, rather than a vertical extrusion.
"""
from pathlib import Path
from io import BytesIO
import numpy as np
from scipy.interpolate import CubicSpline
from shapely.geometry import Polygon, box as sbox
from functools import lru_cache
import manifold3d as m
import trimesh

OUT = Path(__file__).resolve().parent
M, CS = m.Manifold, m.CrossSection
MESH = m.Mesh64
TAU = 2*np.pi

def mesh(v, f):
    obj=M(MESH(np.array(v,np.float64), np.array(f,np.uint64)))
    if obj.status()!=m.Error.NoError:
        raise ValueError(obj.status())
    return obj

def join(xs): return M.batch_boolean(xs,m.OpType.Add)

def loft(rings,cap):
    # rings CCW, from bottom to top. cap = CCW list of triangles on a ring
    n=len(rings[0]); layers=len(rings)
    i=np.arange(n); j=(i+1)%n
    strip=np.stack([np.stack((i,j,i+n),1),np.stack((j,j+n,i+n),1)],1).reshape((-1,3))
    fs=np.concatenate([np.asarray(cap)[:,::-1]]+[strip+n*k for k in range(layers-1)]+[np.asarray(cap)+n*(layers-1)])
    return mesh(np.concatenate(rings),fs)

# -- Hull loft --
# Interpolating stations (one side only), starting at the middle of the transom
# and finishing at the stem. End tangents give smooth centerline radii.
sole_pts = [
 (4.07,0),(4.31,2.66),(5.09,4.87),(6.61,6.71),(9.31,8.06),
 (13.1,9.01),(18.6,9.57),(23.75,9.59),(28.8,9.03),
 (33.25,7.80),(37.05,5.89),(40.19,3.71),(42.50,1.68),
 (43.45,.68),(43.71,.23),(43.76,0)]
rim_pts = [
 (0,0),(.21,3.68),(.97,7.43),(2.54,10.25),(5.31,12.43),
 (10.06,14.20),(16.6,15.17),(24.9,15.50),(31.6,15.32),
 (37.3,14.43),(43.6,12.45),(49.45,9.29),(54.7,5.33),
 (58.4,2.04),(59.65,.83),(59.94,.31),(60,0)]

def fair_table(points):
    p=np.array(points,float); a=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    c=CubicSpline(a,p,bc_type=((1,np.array([0.,1.])),(1,np.array([0.,-1.]))))
    return c(np.linspace(0,a[-1],1451))

def half_poly(P): return Polygon(np.vstack((P, P[-2:0:-1]*[1,-1])))
U=fair_table(rim_pts); U[:,1]*=15.5/U[:,1].max(); U[[0,-1],1]=0
B=fair_table(sole_pts); B[[0,-1],1]=0
POLYS=[half_poly(B),half_poly(U)]
# Normalized arc length stations. The extra ones at the stem resolve its nose.
t=np.unique(np.r_[np.linspace(0,1,193),np.linspace(.946,1,46),np.linspace(0,.09,25)])
@lru_cache(maxsize=None)
def waterline(which,d):
    p=POLYS[which]
    if d: p=p.buffer(-d)
    # A small inside radius where the two sides of the bulwark run together.
    # Ramp it in through the rail, leaving the outer stem finer.
    if d>1.3:
        rr=.75*np.clip((d-1.3)/.48,0,1)
        p=p.buffer(-rr).buffer(rr,quad_segs=24)
    half=p.intersection(sbox(-5,0,65,25))
    coords=np.array(half.exterior.coords[:-1]); coords=coords[np.argsort(coords[:,0],kind='stable')]
    a=np.r_[0,np.cumsum(np.linalg.norm(np.diff(coords,axis=0),axis=1))]; a/=a[-1]
    r=np.stack([np.interp(t,a,coords[:,i]) for i in (0,1)],1)
    r[[0,-1],1]=0
    return r

def sheer(x):
    return 13.55 - .0510*x + .00360*x*x

def deck_z(x):
    # Level working deck aft and through the house. Forward, a little spring
    # to the foredeck follows the increasing flare of the frames.
    u=np.maximum(x-34.0,0.)
    return 11.00+.067*(u-1.6*(1-np.exp(-u/1.6)))

def half_ring(p,z):
    h=np.stack([p[:,0],-p[:,1],z+np.zeros(len(p))],axis=1)
    return np.concatenate([h,h[-2:0:-1]*[1,-1,1]])

def hull_cap(n):
    # connect transverse chords, not a fan: permits a deck rising to the bow
    f=[]; count=n*2-2
    for i in range(n-1):
        j=i+1; k=(-j)%count; l=(-i)%count
        if j!=k: f.append((i,j,k))
        if i!=l: f.append((i,k,l))
    return f

def bilge(base,top,s):
    # Faster section expansion low down than high up. Relatively straight
    # topsides flow into the much more rounded lower body.
    s=np.asarray(s); bend=s*(1-s); heel=(1-np.exp(-8*s))*(1-s)
    fx=s+.38*bend+.046*heel
    fy=s+.71*bend+.105*heel
    return np.stack([base[:,0]+fx*(top[:,0]-base[:,0]),
                     base[:,1]+fy*(top[:,1]-base[:,1])],axis=1)

def hull_body():
    rs=[]; base=waterline(0,0.); top=waterline(1,.155)
    z=sheer(top[:,0])-1.23
    for s in np.unique(np.r_[np.linspace(0,1,39),.009,.018,.039]):
        rs.append(half_ring(bilge(base,top,s),s*z))
    # The beaded edge is built into the loft so it follows the rising sheer
    for d,h in [(.149,-1.17),(.125,-1.12),(.063,-1.055),(.023,-.99),
                (.009,-.91),(0.,-.80),(0.,-.34),(.016,-.237),
                (.061,-.146),(.132,-.072),(.223,-.022),(.338,0),
                (1.455,0),(1.566,-.022),(1.667,-.080),(1.735,-.167),
                (1.77,-.25),(1.78,-.34)]:
        p=waterline(1,d);rs.append(half_ring(p,sheer(p[:,0])+h))
    def inner_foot(d,extra):
        it=waterline(1,1.78+d); ib=waterline(0,1.625+d)
        iz=sheer(it[:,0])-.34
        s=(deck_z(it[:,0])+extra)/iz
        for _ in range(6):
            p=bilge(ib,it,s); s=(deck_z(p[:,0])+extra)/iz
        return ib,it,iz,s
    radius=.34
    ib,it,iz,foot=inner_foot(0.,radius)
    for q in np.linspace(1,0,23)[1:]:
        s=foot+(1-foot)*q
        rs.append(half_ring(bilge(ib,it,s),s*iz))
    for ang in np.linspace(0,np.pi/2,8)[1:]:
        ib,it,iz,s=inner_foot(radius*(1-np.cos(ang)),radius*(1-np.sin(ang)))
        rs.append(half_ring(bilge(ib,it,s),s*iz))
    return loft(rs,hull_cap(len(t)))

# -- Rounded rectangular lofts --
# Vertex order supports transverse cap strips for the cambered roof.
def rect_loop(x0,x1,hw,r, zfunc, nstra=28, narc=10):
    # Emit points in pairs at each successive Y. x0,x1 can be scalars or
    # functions of Z, which lets the forward face of the house have a rake.
    th=np.linspace(0,np.pi/2,narc+1)
    ys=np.r_[-hw+r*(1-np.cos(th)),np.linspace(-hw+r,hw-r,nstra+1)[1:-1],hw-r+r*np.sin(th)]
    ds=np.r_[r*(1-np.sin(th)),np.zeros(nstra-1),r*(1-np.cos(th))]
    z=zfunc(ys) if callable(zfunc) else np.full_like(ys,zfunc)
    xa=x0(z) if callable(x0) else x0; xf=x1(z) if callable(x1) else x1
    front=np.stack((xf-ds+np.zeros_like(z),ys,z),1)
    back=np.stack((xa+ds+np.zeros_like(z),ys,z),1)
    return np.concatenate([front,back[::-1]])

def rect_cap(ring):
    n=len(ring)//2; f=[]
    for i in range(n-1):
        k=2*n-1-i
        f.extend([(i,i+1,k-1),(i,k-1,k)])
    return f

def rect_loft(rs): return loft(rs,rect_cap(rs[0]))

def prism(coord, dist, matrix):
    return M.extrude(CS([np.asarray(coord)]),dist).transform(np.array(matrix,float))

# Roof cap grids: sampling in both directions preserves the very low pitch
# of the crown across the long flat-looking stretches between its corners.
def rect_grid(x0,x1,hw,r, fn):
    lp=rect_loop(x0,x1,hw,r,0.,nstra=36,narc=10); n=len(lp)//2
    xf,y=lp[:n,:2].T; xa=lp[:n-1:-1,0]; u=np.linspace(0.,1.,63)
    x=xa[:,None]*(1.-u[None,:])+xf[:,None]*u[None,:]
    y=np.broadcast_to(y[:,None],x.shape)
    return np.stack((x,y,fn(x,y)),2)

def grid_loft(grids):
    ny,nx=grids[0].shape[:2]; idx=np.arange(nx*ny).reshape(ny,nx)
    edge=np.r_[idx[0,:-1],idx[:-1,-1],idx[-1,:0:-1],idx[:0:-1,0]]
    cap=np.stack([np.stack([idx[:-1,:-1],idx[:-1,1:],idx[1:,1:]],2),
                  np.stack([idx[:-1,:-1],idx[1:,1:],idx[1:,:-1]],2)],2).reshape(-1,3)
    # cap vertices are kept on just the two boundary layers of the slab
    verts=[grids[0].reshape(-1,3)]; fs=[cap[:,::-1]]; ids=edge
    n=nx*ny
    for i,g in enumerate(grids[1:]):
        if i==len(grids)-2:
            verts.append(g.reshape(-1,3)); nxt=edge+n;fs.append(cap+n)
        else:
            verts.append(g.reshape(-1,3)[edge]); nxt=np.arange(len(edge))+n
        fs.extend((np.stack([ids,np.roll(ids,-1),nxt],1),np.stack([np.roll(ids,-1),np.roll(nxt,-1),nxt],1)))
        ids=nxt;n+=len(verts[-1])
    return mesh(np.vstack(verts),np.vstack(fs))

def rounded_profile(u0,u1,v0,v1,r):
    ps=[]
    for cu,cv,a in [(u1-r,v1-r,0),(u0+r,v1-r,90),(u0+r,v0+r,180),(u1-r,v0+r,270)]:
        th=np.deg2rad(np.linspace(a,a+90,17)); ps.extend(np.stack([cu+r*np.cos(th),cv+r*np.sin(th)],1))
    return np.array(ps)

def turned(x,y,rz,N=160):
    # Solid of revolution from a list of (radius,height) contour points.
    a=np.linspace(0,TAU,N,endpoint=False)
    rs=[np.stack([x+r*np.cos(a),y+r*np.sin(a),np.full(N,z)],1) for r,z in rz]
    return loft(rs,[(0,i,i+1) for i in range(1,N-1)])

def roof_z(y):
    return 40.0-(85-np.sqrt(85**2-y*y))

BACK=18.10
HW=9.36
roof_mid=27.32

def fore(z): return 39.77-.138*(z-11.0)

def bridge():
    roof_th=1.60
    # Round the toe of the bulkhead out onto the deck. Each toe station
    # follows the actual deck, including the start of the forecastle.
    def toe_loop(off,h):
        p=rect_loop(BACK-off,fore(11.0)+off,HW+off,.82+off,11.+h)
        pc=(p[:,0]-p[:,0].min())/(p[:,0].max()-p[:,0].min())
        x=p[:,0].copy()
        for i in range(4):
            z=deck_z(x)+h
            x=p[:,0]+pc*(fore(z)-fore(11.0))
        p[:,0]=x; p[:,2]=z
        return p
    rad=.74; rs=[toe_loop(rad,-.36)]
    for t0 in np.linspace(0,np.pi/2,10):
        rs.append(toe_loop(rad*(1-np.sin(t0)),rad*(1-np.cos(t0))))
    rs.append(rect_loop(BACK,fore,HW,.82,lambda y:roof_z(y)-roof_th+.20))
    outer=rect_loft(rs)
    inner=rect_loft([rect_loop(BACK+1.59,lambda z:fore(z)-1.65,HW-1.56,.43,zz) for zz in [9.6,42.]])
    house=outer-inner
    # Arched companionways. The rolled edge of each doorway is part of the
    # negative tool, so the cut continues cleanly from outside to inside.
    def passage(e):
        cx=26.59; r=6.12+e; spring=28.52; z0=11.52-e; cr=.48+e
        def arc(x,z,r,a,b,n):
            t=np.linspace(a,b,n)*np.pi/180
            return np.stack([x+r*np.cos(t),z+r*np.sin(t)],1)
        return np.concatenate([arc(cx+r-cr,z0+cr,cr,-90,0,14),
                  arc(cx,spring,r,0,180,97),arc(cx-r+cr,z0+cr,cr,180,270,14)])
    rs=[]
    for y,e in [(HW+1,.22),(HW,.22),(HW-.018,.131),(HW-.065,.065),
                (HW-.135,.016),(HW-.22,0),(-HW+.22,0),(-HW+.135,.016),
                (-HW+.065,.065),(-HW+.018,.131),(-HW,.22),(-HW-1,.22)]:
        x,z=passage(e).T
        rs.append(np.stack((x,np.full_like(x,y),z),1))
    door=loft(rs,[(0,i,i+1) for i in range(1,len(rs[0])-1)])
    house-=door
    # The parallel faces at the throat of the front light measure 10.5 x 9.5.
    # Cast the small edge rounds on the same raked plane as the bulkhead.
    rs=[]
    for off,e in [(-2.4,.13),(-1.65,.13),(-1.63,.064),(-1.57,.012),(-1.51,0),
                  (-.23,0),(-.144,.016),(-.069,.068),(-.020,.137),(0,.23),(.85,.23)]:
        y,z=rounded_profile(-5.25-e,5.25+e,25.65-e,35.15+e,.82+e).T
        rs.append(np.stack((fore(z)+off,y,z),1))
    window=loft(rs,[(0,i,i+1) for i in range(1,len(rs[0])-1)])
    house-=window
    # Circular port in the after bulkhead. Outer flange, seating fillet, and
    # very light rounds either side of the horizontal cylindrical bore.
    pz=30.05
    def port_tool(rz):
        return turned(0,0,rz,156).rotate((0,90,0)).translate((BACK-.88,0,pz))
    surround=port_tool([(5.65,0),(5.72,.012),(5.79,.061),(5.833,.126),
                        (5.85,.20),(5.85,.62),(5.87,.72),(5.925,.80),
                        (6.015,.86),(6.12,.885),(6.12,1.04)])
    cut=port_tool([(4.66,-.65),(4.66,0),(4.59,.017),(4.535,.060),
                   (4.508,.104),(4.50,.16),(4.50,2.39),(4.515,2.435),
                   (4.58,2.48),(4.58,3.1)])
    house=(house+surround)-cut
    # Rolled arrises on the roof. Its front and rear edges follow the camber.
    roof=[]; x0=roof_mid-11.50; x1=roof_mid+11.50; w=11.48
    for d,h in [(.21,-roof_th),(.102,-roof_th+.03),(.034,-roof_th+.095),(.004,-roof_th+.165),
                (0.,-roof_th+.215),(0.,-.22),(.012,-.153),(.05,-.085),(.115,-.027),(.21,0.)]:
        roof.append(rect_grid(x0+d,x1-d,w-d,.9-d,lambda x,y:roof_z(y)-(x-29.)**2/230.+h))
    hat=grid_loft(roof)
    # Chimney, its flared foot, and the bore under the lip
    cx=29.2
    stack=turned(cx,0,[(3.66,36.55),(3.66,38.94),(5.14,39.40),(5.14,39.81),
                        (5.03,39.86),(4.93,39.93),(4.87,40.03),(4.85,40.18),
                        (4.85,41.37),(4.829,41.49),(4.76,41.59),(4.67,41.65),
                        (4.36,41.71),(3.76,42.09),(3.62,42.23),(3.53,42.40),
                        (3.50,42.57),(3.50,47.925),(3.484,47.970),(3.432,48.)])
    bore=turned(cx,0,[(1.50,37.00),(1.50,47.90),(1.58,48.00),(1.58,49.)])
    return join([house,hat,stack])-bore

# -- Deck equipment --
H0,H1=6.17,16.98
HZ=17.67

def hatch():
    # Four walls of the open square-cornered hatch. Modest edge softening
    # retains the straight parallel measuring faces.
    rs=[]
    for d,z in [(-.42,10.65),(-.42,11.),(-.256,11.032),(-.128,11.120),
                (-.050,11.23),(-.01,11.34),(0.,11.43),(0.,HZ-.14),(.026,HZ-.063),(.078,HZ-.015),(.14,HZ)]:
        rs.append(rect_loop(H0+d,H1-d,6.-d,.39-d,z))
    return rect_loft(rs)

def hatch_void():
    rs=[]
    for d,z in [(-.29,HZ-9.),(-.145,HZ-8.961),(-.039,HZ-8.855),(0.,HZ-8.71),(0.,HZ-.14),(.018,HZ-.067),(.075,HZ-.018),(.14,HZ),(.14,HZ+1.)]:
        rs.append(rect_loop(H0+1.405-d,H1-1.405+d,5.0+d,max(.13,.28+d),z))
    return rect_loft(rs)

def towing_boss():
    return turned(3.46,0,[(2.59,10.65),(2.59,11.0),(2.45,11.045),
                 (2.34,11.14),(2.265,11.28),(2.24,11.44),
                 (2.24,14.21),(2.223,14.30),(2.17,14.37),(2.085,14.4)],120)

def hawse(hull):
    # Port and starboard hawseholes bored into the flaring bow panels
    res=hull
    for sg in [-1,1]:
        axis=np.array((.48,sg*.877,-.030)); axis/=np.linalg.norm(axis)
        zz=np.array((0.,0.,1.)); b=np.cross(zz,axis); b/=np.linalg.norm(b); c=np.cross(axis,b)
        orig=np.array((53.55,sg*5.00,17.68))
        def drill(r,lo,hi):
            mat=np.column_stack([b,c,axis,orig+lo*axis]); return M.cylinder(hi-lo,r,circular_segments=120).transform(mat)
        # Slight proud edge on the outside of the opening, formed to the skin
        edge=(hull.translate(tuple(axis*.12)) ^ drill(2.40,-1.5,2.9))
        res=(res+edge)-drill(2.0,-4.6,3.)
    return res

# Small type on the molds. The transom text is projected onto the plaque.
def letter_section(text,width,italic=False):
    from matplotlib.textpath import TextPath
    from matplotlib.font_manager import FontProperties
    prop=FontProperties(family='Liberation Sans',style='italic' if italic else 'normal',weight='bold')
    path=TextPath((0,0),text,size=10,prop=prop)
    loops=path.to_polygons()
    pts=np.concatenate(loops); lo=np.min(pts,axis=0); hi=np.max(pts,axis=0)
    mid=(hi+lo)*.5; scale=width/(hi[0]-lo[0])
    return CS([(p-mid)*scale for p in loops],m.FillRule.EvenOdd)

def add_transom_tag(hull,boat):
    # A very shallow cartouche on the (curved, slightly raked) transom
    yz=rounded_profile(-6.86,6.86,6.48,10.09,.48)
    clip=prism(yz,5.,[[0,0,1,-.5],[1,0,0,0],[0,1,0,0]])
    plaque=hull.translate((-.26,0,0)) ^ clip
    text=M.extrude(letter_section('#3DBenchy',12.22),5.0).transform(np.array([[0,0,-1,4.5],[-1,0,0,0],[0,1,0,8.285]]))
    label=hull.translate((-.40,0,0)) ^ text
    return join([boat,plaque,label])

def build():
    hull=hull_body()
    # Account for the sub-micron difference between the spline's extremum
    # and the maximum sampled waterline station, before adding fittings.
    xmin,ymin,zmin,xmax,ymax,zmax=hull.bounding_box()
    hull=hull.scale((1,31./(ymax-ymin),1))
    boat=join([hawse(hull), bridge(), hatch(), towing_boss()])-hatch_void()
    boat-=turned(3.46,0,[(1.10,8.10),(1.10,14.28),(1.13,14.355),(1.21,14.40),(1.21,15.2)],120)
    boat=add_transom_tag(hull,boat)
    # Recessed lettering; it reads normally when the sole faces the viewer.
    text=M.extrude(letter_section('CT3D.xyz',28.6,True),.58).rotate((180,0,0)).translate((22.9,0,.30))
    return (boat-text).simplify(.0004)

def save(obj):
    if obj.status()!=m.Error.NoError or obj.is_empty(): raise ValueError(obj.status())
    # Local tessellation on the larger planar areas gives the same clean
    # planar highlights as the ruled surfaces in the lofted parts.
    obj=obj.refine_to_length(1.55)
    ms=obj.to_mesh64(); tm=trimesh.Trimesh(ms.vert_properties[:,:3],ms.tri_verts,process=False)
    data=tm.export(file_type='stl')
    # Check the *exported*, single-precision STL too, before replacing it.
    check=trimesh.load(BytesIO(data),file_type='stl',force='mesh')
    expected=np.array([[0,-15.5,0],[60,15.5,48]])
    if not (check.is_volume and check.body_count==1 and
            np.allclose(check.bounds,expected,atol=.001,rtol=0)):
        raise ValueError("Unexpected STL topology or bounds")
    print('Verified solid STL:',len(check.faces),'triangles; dimensions',check.extents,
          'mm; volume',round(check.volume,2),'mm^3')
    (OUT/'benchy.stl').write_bytes(data)

if __name__=='__main__': save(build())
