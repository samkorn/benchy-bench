// Parametric memory-built 3DBenchy-style tugboat, millimetres.
// Stern at X=0, bow at X=60, centreline Y=0, keel at Z=0.
$fn = 48;

// x, half-beam at deck edge, keel baseline, deck-edge height
stations = [
 [0,   13.1, 4.5, 14.0],
 [1,   13.4, 2.7, 14.05],
 [3,   13.9, 0.7, 14.0],
 [6,   14.5, 0.05,13.85],
 [12,  15.25,0.0, 13.65],
 [20,  15.5, 0.0, 13.5],
 [30,  15.5, 0.0, 13.5],
 [38,  15.05,0.0, 13.6],
 [44,  14.25,0.25,13.85],
 [48,  12.65,0.9, 14.1],
 [52,  9.8,  2.5, 14.55],
 [55,  7.2,  4.8, 14.95],
 [58,  3.9,  7.8, 15.1],
 [59.5,1.3,  9.5, 15.15],
 [60,  0.12, 10.2,15.15]
];

function col_slope(c,i) =
    i==0 ? (stations[1][c]-stations[0][c])/(stations[1][0]-stations[0][0]) :
    i>=len(stations)-1 ? (stations[len(stations)-1][c]-stations[len(stations)-2][c])/(stations[len(stations)-1][0]-stations[len(stations)-2][0]) :
    (stations[i+1][c]-stations[i-1][c])/(stations[i+1][0]-stations[i-1][0]);
function interp_col(x, c, i=0) =
    i >= len(stations)-1 ? stations[len(stations)-1][c] :
    x <= stations[i+1][0] ?
        let(x0=stations[i][0], x1=stations[i+1][0], h=x1-x0, t=(x-x0)/h,
            t2=t*t, t3=t2*t,
            h00=2*t3-3*t2+1, h10=t3-2*t2+t,
            h01=-2*t3+3*t2, h11=t3-t2)
        h00*stations[i][c] + h10*h*col_slope(c,i) +
        h01*stations[i+1][c] + h11*h*col_slope(c,i+1) :
        interp_col(x,c,i+1);

// Cross section perimeter, clockwise when viewed from the stern.
// The upper edge is flat; lower chine turns in toward the flat keel.
section = [
 [-1.0,1,0], [-0.50,1,0], [0,1,0], [0.50,1,0], [1.0,1,0],
 [0.995,0,0.58], [0.94,0,0.34], [0.76,0,0.10], [0.56,0,0],
 [0.28,0,0], [-0.28,0,0], [-0.56,0,0], [-0.76,0,0.10],
 [-0.94,0,0.34], [-0.995,0,0.58], [-1.0,1,-0.5]
];
N = len(section);
// 240 transverse stations keep the stem and chine smooth and triangulated.
xs = [for (i=[0:240]) i*0.25];
M = len(xs);
function secpoint(x,j) =
    let(w=min(15.5,max(0.12,interp_col(x,1))), zb=max(0,interp_col(x,2)), zt=interp_col(x,3))
    [x, section[j][0]*w,
     section[j][1] == 1 ? zt+section[j][2] : zb+section[j][2]*(zt-zb)];

hull_pts = concat(
    [for (i=[0:M-1]) for (j=[0:N-1]) secpoint(xs[i],j)],
    [[0,0,(interp_col(0,2)+interp_col(0,3))/2],
     [60,0,(interp_col(60,2)+interp_col(60,3))/2]]
);
hull_faces = concat(
    [for (i=[0:M-2]) for (j=[0:N-1])
        [i*N+j, (i+1)*N+j, (i+1)*N+(j+1)%N]],
    [for (i=[0:M-2]) for (j=[0:N-1])
        [i*N+j, (i+1)*N+(j+1)%N, i*N+(j+1)%N]],
    [for (j=[0:N-1]) [M*N, j, (j+1)%N]],
    [for (j=[0:N-1]) [M*N+1, (M-1)*N+(j+1)%N, (M-1)*N+j]]
);

module hull_shell() {
    polyhedron(points=hull_pts, faces=hull_faces, convexity=10);
}

module round_rect(w,h,r) {
    offset(r=r) square([w-2*r,h-2*r], center=true);
}

module wheelhouse() {
    difference() {
        // Raked front and aft faces, with the house tied into the deck.
        rotate([90,0,0])
            linear_extrude(height=16.4, center=true, convexity=8)
                polygon([[10.25,13.25],[31.05,13.25],[29.90,31.45],[10.85,31.45]]);

        // Hollow wheelhouse, leaving a solid floor and a thick roof cap.
        rotate([90,0,0])
            linear_extrude(height=14.0, center=true, convexity=8)
                polygon([[11.45,14.65],[29.10,14.65],[28.55,31.35],[11.60,31.35]]);

        // Two rounded rectangular side windows on each side.
        for (xc=[15.9,23.25])
            rotate([90,0,0])
                linear_extrude(height=20, center=true)
                    translate([xc,23.0]) round_rect(5.25,5.35,0.55);

        // Paired front windscreen panes, facing the bow (+X).
        for (yc=[-3.0,3.0])
            translate([30.4,0,0])
                rotate([90,0,90])
                    linear_extrude(height=4.5, center=true)
                        translate([yc,23.8]) round_rect(5.15,5.55,0.5);

        // Two small aft-facing cabin windows.
        for (yc=[-2.7,2.7])
            translate([10.55,0,0])
                rotate([90,0,90])
                    linear_extrude(height=4.5, center=true)
                        translate([yc,23.2]) round_rect(4.25,4.65,0.45);
    }
}

module roof() {
    // Overhanging rounded wheelhouse roof with a shallow fascia.
    translate([20.55,0,31.25])
        linear_extrude(height=2.1)
            round_rect(23.2,19.0,0.8);
}

module funnel() {
    // Tall stack with flared foot and characteristic flared top lip.
    difference() {
        union() {
            translate([18.0,0,33.30]) {
                cylinder(h=0.9, r1=3.05, r2=2.55);
                translate([0,0,0.85]) cylinder(h=11.0, r=2.25);
                translate([0,0,11.75]) cylinder(h=1.45, r1=2.25, r2=2.85);
                translate([0,0,13.15]) cylinder(h=1.55, r=2.85);
            }
        }
        // Blind circular flue opening through the top lip, stopping in the stack.
        translate([18.0,0,45.65]) cylinder(h=2.5, r=1.35);
    }
}

module deck_fittings() {
    // Small stern mooring bollards, moulded into the aft deck.
    for (yy=[-7.4,7.4]) {
        translate([3.3,yy,13.65]) cylinder(h=0.45,r=1.15);
        translate([3.3,yy,14.0]) cylinder(h=1.7,r=0.72);
        translate([3.3,yy,15.45]) cylinder(h=0.35,r1=0.78,r2=0.68);
    }
    // A pair of low cleats on the forward deck.
    for (yy=[-3.2,3.2]) {
        translate([51.5,yy,14.15]) cylinder(h=0.65,r=0.85);
        translate([51.5,yy,14.65]) cylinder(h=1.15,r=0.48);
    }
}

// Single connected CSG solid with a small blind hawse opening at the bow.
difference() {
    union() {
        hull_shell();
        wheelhouse();
        roof();
        funnel();
        deck_fittings();
    }
    translate([56.7,0,10.7]) cylinder(h=6.0,r=0.78);
}
