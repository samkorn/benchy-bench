"""A 3DBenchy-style boat, modelled from memory with build123d.

Nothing here is traced from the published model: the overall envelope and
the headline feature sizes are the ones the Benchy is known for, and every
curve in between is a guess at the shape.

Axes: +X is the bow, +Y is port, +Z is up. The stern sits at X = 0 and the
flat bottom at Z = 0.
"""

from math import atan2, cos, degrees, pi, radians, sin, tan
from pathlib import Path

import numpy as np
from build123d import (
    Align,
    Box,
    Circle,
    Cylinder,
    Face,
    FontStyle,
    Part,
    Plane,
    Polyline,
    Pos,
    Rectangle,
    RectangleRounded,
    Rot,
    Solid,
    Spline,
    Text,
    Wire,
    export_step,
    export_stl,
    extrude,
    fillet,
    mirror,
)

OUT_DIR = Path(__file__).parent / 'out'

# Overall envelope.
LENGTH = 60.0
WIDTH = 31.0
HEIGHT = 48.0

# Hull.
HALF_BEAM = WIDTH / 2
BOTTOM_HALF_BEAM = 11.0
BILGE_HEIGHT = 12.0
BILGE_POWER = 2.2
X_MAX_BEAM = 26.0
SHEER_AFT = 13.5
SHEER_BOW = 19.5
SHEER_RISE_START = 26.0
BOW_OVERHANG_DEG = 40.0
BOW_TOP_SLOPE = 0.45
BOW_SHARPNESS = 1.5
STERN_SQUARENESS = 5.0
STERN_TAPER = 0.08
TRANSOM_RAKE = 0.2
TRANSOM_BULGE = 0.6
HULL_LEVELS = (0.0, 1.5, 4.0, 8.0, 12.0, 16.5, 21.0)
OUTLINE_POINTS = 60

# Deck and bulwark.
BULWARK_THICKNESS = 1.7
BULWARK_HEIGHT = 2.4
BOW_INSET = 1.6
DECK_LEVELS = (8.0, 12.0, 16.5, 21.0)
DECK_AFT = SHEER_AFT - BULWARK_HEIGHT

# Bridge (cabin).
CABIN_AFT = 21.0
CABIN_FRONT_FOOT = 41.5
CABIN_FRONT_HEAD = 38.3
CABIN_HALF_WIDTH = 9.0
CABIN_WALL = 1.8
CABIN_BASE = 9.5
CABIN_CORNER = 2.0
WINDOW_Z = 26.5
FRONT_WINDOW = (10.5, 9.5)
REAR_WINDOW_INNER = 9.0
REAR_WINDOW_OUTER = 12.0
FRAME_DEPTH = 0.3
DOOR_X = 30.0
DOOR_WIDTH = 8.0
DOOR_SPRING = 24.5

# Roof.
ROOF_LENGTH = 23.0
ROOF_WIDTH = 21.0
ROOF_TILT_DEG = 5.5
ROOF_X = 30.0
ROOF_Z = 34.5
ROOF_EDGE = 2.0
ROOF_CROWN = 3.2
ROOF_CORNER = 3.0

# Chimney.
CHIMNEY_X = 27.5
CHIMNEY_OUTER = 7.0
CHIMNEY_INNER = 3.0
CHIMNEY_DEPTH = 11.0

# Cargo box on the aft deck.
BOX_X = 8.5
BOX_OUTER = (10.81, 12.0)
BOX_INNER = (7.0, 8.0)
BOX_DEPTH = 9.0

# Hawsepipes.
HAWSE_X = 49.5
HAWSE_Z = 10.5
HAWSE_INNER = 4.0
HAWSE_OUTER = 5.6
HAWSE_DEPTH = 2.5

# Fishing-rod holder.
ROD_POS = (7.0, 8.6)
ROD_OUTER = 3.4
ROD_INNER = 1.8
ROD_LEAN_DEG = 20.0
ROD_HEIGHT = 4.0

# Helm.
WHEEL_X = 33.6
WHEEL_Z = 18.6
WHEEL_RADIUS = 3.7
WHEEL_RIM = 0.9
WHEEL_SPOKES = 6
CONSOLE_TOP = 20.8

# Lettering.
NAMEPLATE_TEXT = '3DBenchy'
NAMEPLATE_Z = 7.5
NAMEPLATE_SIZE = (14.0, 4.4)
NAMEPLATE_PROUD = 0.25
LETTER_HEIGHT = 0.1
BOTTOM_TEXT = 'CT3D.xyz'
BOTTOM_TEXT_DEPTH = 0.3
FONT = 'Arial'


def main() -> None:
    boat = build_benchy()
    report(boat)
    export(boat)


def build_benchy() -> Part:
    """Assemble the whole boat as one solid."""
    boat = build_hull()
    boat += build_cabin_shell() + build_roof()
    boat -= cabin_cavity()
    boat -= door_cutter()
    boat = add_windows(boat)
    boat += build_helm()
    boat = add_chimney(boat)
    boat = add_cargo_box(boat)
    boat = add_hawsepipes(boat)
    boat = add_rod_holder(boat)
    boat = add_nameplate(boat)
    boat = add_bottom_text(boat)
    return boat


# --- Hull ----------------------------------------------------------------

def build_hull() -> Part:
    """Loft the hull through waterlines, trim the sheer, sink the deck."""
    hull = loft_waterlines(HULL_LEVELS, inset=0.0)
    hull -= slab_above(sheer_z)
    well = loft_waterlines(DECK_LEVELS, inset=BULWARK_THICKNESS)
    hull -= well & slab_above(deck_z)
    return hull


def loft_waterlines(levels: tuple[float, ...], inset: float) -> Solid:
    wires = [waterline(z, inset) for z in levels]
    return Solid.make_loft(wires)


def waterline(z: float, inset: float) -> Wire:
    """Closed plan-view outline of the hull at height z."""
    pts = half_outline(z, inset)
    port = Spline([(x, y, z) for x, y in pts])
    starboard = Spline([(x, -y, z) for x, y in pts[::-1]])
    return Wire([port, starboard])


def half_outline(z: float, inset: float) -> np.ndarray:
    """Port-side outline from the stern centre to the bow tip.

    The run aft of the widest station is a quarter superellipse, which
    gives a nearly flat transom and rounded quarters; forward of it the
    outline closes to a tightly rounded stem. Points come back evenly
    spaced along the curve so the spline through them stays calm.
    """
    half = half_beam(z) - inset
    x_stern = stern_x(z) + inset
    x_bow = bow_x(z) - BOW_INSET * inset

    phi = np.linspace(0.0, pi / 2, 400)
    power = 2.0 / STERN_SQUARENESS
    run = np.cos(phi) ** power
    spread = np.sin(phi) ** power
    quarter = X_MAX_BEAM - x_stern - TRANSOM_BULGE
    x_aft = X_MAX_BEAM - quarter * run - TRANSOM_BULGE * (1 - spread**2)
    y_aft = half * spread * (1 - STERN_TAPER * run**2)

    theta = np.linspace(0.0, pi / 2, 400)[1:]
    x_fore = X_MAX_BEAM + (x_bow - X_MAX_BEAM) * np.sin(theta)
    y_fore = half * np.cos(theta) ** BOW_SHARPNESS

    dense = np.column_stack([
        np.concatenate([x_aft, x_fore]),
        np.concatenate([y_aft, y_fore])
    ])
    return resample_evenly(dense, OUTLINE_POINTS)


def resample_evenly(points: np.ndarray, count: int) -> np.ndarray:
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    travelled = np.concatenate([[0.0], np.cumsum(steps)])
    targets = np.linspace(0.0, travelled[-1], count)
    return np.column_stack([
        np.interp(targets, travelled, points[:, 0]),
        np.interp(targets, travelled, points[:, 1])
    ])


def half_beam(z: float) -> float:
    """Half breadth at the widest station: a round bilge, then plumb."""
    shortfall = max(0.0, 1.0 - z / BILGE_HEIGHT) ** BILGE_POWER
    return HALF_BEAM - (HALF_BEAM - BOTTOM_HALF_BEAM) * shortfall


def stern_x(z: float) -> float:
    """Aft-most point of the transom, which leans aft as it rises."""
    return TRANSOM_RAKE * (SHEER_AFT - z)


def bow_x(z: float) -> float:
    """Stem profile: 40 degrees off the plate, steepening to the tip."""
    foot_slope = 1.0 / tan(radians(BOW_OVERHANG_DEG))
    curve = (foot_slope - BOW_TOP_SLOPE) / (2 * SHEER_BOW)
    foot = LENGTH - foot_slope * SHEER_BOW + curve * SHEER_BOW**2
    return foot + foot_slope * z - curve * z**2


def sheer_z(x: float) -> float:
    """Height of the gunwale: level aft, sweeping up to the bow."""
    if x <= SHEER_RISE_START:
        return SHEER_AFT
    along = (x - SHEER_RISE_START) / (LENGTH - SHEER_RISE_START)
    return SHEER_AFT + (SHEER_BOW - SHEER_AFT) * along**2


def deck_z(x: float) -> float:
    return sheer_z(x) - BULWARK_HEIGHT


def slab_above(height_at, ceiling: float = 60.0) -> Part:
    """Everything above a fore-and-aft profile, across the full beam."""
    xs = np.linspace(-8.0, LENGTH + 8.0, 50)
    profile = Spline([(x, 0.0, height_at(x)) for x in xs])
    closing = Polyline(
        (xs[-1], 0.0, height_at(xs[-1])),
        (xs[-1], 0.0, ceiling),
        (xs[0], 0.0, ceiling),
        (xs[0], 0.0, height_at(xs[0]))
    )
    face = Face(Wire([profile, *closing.edges()]))
    return extrude(face, amount=WIDTH, dir=(0, 1, 0), both=True)


def hull_side_y(x: float, z: float) -> float:
    """Half breadth of the hull at a station forward of the widest."""
    reach = (x - X_MAX_BEAM) / (bow_x(z) - X_MAX_BEAM)
    return half_beam(z) * (1.0 - reach**2) ** (BOW_SHARPNESS / 2)


# --- Bridge --------------------------------------------------------------

def build_cabin_shell() -> Part:
    """Solid bridge block: plumb aft wall, raked front, rounded corners."""
    head = roof_underside_z(CABIN_FRONT_HEAD) + 0.6
    block = xz_prism(
        [
            (CABIN_AFT, CABIN_BASE),
            (CABIN_FRONT_FOOT, CABIN_BASE),
            (CABIN_FRONT_HEAD, head),
            (CABIN_AFT, roof_underside_z(CABIN_AFT) + 0.6)
        ],
        CABIN_HALF_WIDTH
    )
    uprights = block.edges().filter_by(
        lambda e: abs(e.tangent_at(0.5).Z) > 0.9 and e.length > 10
    )
    return fillet(uprights, CABIN_CORNER)


def cabin_cavity() -> Part:
    """Interior of the bridge, from the aft-deck level to the roof."""
    aft = CABIN_AFT + CABIN_WALL
    head_x = cabin_front_x(ROOF_Z) - CABIN_WALL
    return xz_prism(
        [
            (aft, DECK_AFT),
            (cabin_front_x(DECK_AFT) - CABIN_WALL, DECK_AFT),
            (head_x, roof_underside_z(head_x)),
            (aft, roof_underside_z(aft))
        ],
        CABIN_HALF_WIDTH - CABIN_WALL
    )


def door_cutter() -> Part:
    """Arched doorway through both side walls."""
    reach = 2 * (CABIN_HALF_WIDTH + 1.0)
    opening = Pos(DOOR_X, 0, (DECK_AFT + DOOR_SPRING) / 2) * Box(
        DOOR_WIDTH,
        reach,
        DOOR_SPRING - DECK_AFT
    )
    arch = Pos(DOOR_X, 0, DOOR_SPRING) * Rot(90, 0, 0) * Cylinder(
        DOOR_WIDTH / 2,
        reach
    )
    return opening + arch


def add_windows(boat: Part) -> Part:
    """Rectangular front window and round, framed rear window."""
    lean = radians(cabin_rake_deg())
    front = Plane(
        origin=(cabin_front_x(WINDOW_Z), 0, WINDOW_Z),
        x_dir=(0, 1, 0),
        z_dir=(cos(lean), 0, sin(lean))
    )
    width, height = FRONT_WINDOW
    boat -= extrude(front * Rectangle(width, height), 1.0, both=True)
    boat -= extrude(front * Rectangle(width, height), -5.0)

    rear = Plane(
        origin=(CABIN_AFT, 0, WINDOW_Z),
        x_dir=(0, -1, 0),
        z_dir=(-1, 0, 0)
    )
    boat += extrude(rear * Circle(REAR_WINDOW_OUTER / 2), FRAME_DEPTH)
    boat -= extrude(rear * Circle(REAR_WINDOW_INNER / 2), 1.0, both=True)
    boat -= extrude(rear * Circle(REAR_WINDOW_INNER / 2), -5.0)
    return boat


def build_helm() -> Part:
    """Console under the front window with a spoked steering wheel."""
    low = (Align.MIN, Align.CENTER, Align.MIN)
    console_x = WHEEL_X + 1.4
    console = Pos(console_x, 0, DECK_AFT - 0.5) * Box(
        cabin_front_x(CONSOLE_TOP) - 0.6 - console_x,
        7.0,
        CONSOLE_TOP - DECK_AFT + 0.5,
        align=low
    )
    disc = Cylinder(WHEEL_RADIUS, WHEEL_RIM)
    disc -= Cylinder(WHEEL_RADIUS - WHEEL_RIM, WHEEL_RIM + 1.0)
    disc += Cylinder(1.1, WHEEL_RIM)
    for k in range(WHEEL_SPOKES):
        disc += Rot(0, 0, 360 / WHEEL_SPOKES * k) * Box(
            WHEEL_RADIUS - 0.3,
            0.7,
            WHEEL_RIM - 0.2,
            align=(Align.MIN, Align.CENTER, Align.CENTER)
        )
    wheel = Pos(WHEEL_X, 0, WHEEL_Z) * Rot(0, 90, 0) * disc
    shaft = Pos(WHEEL_X, 0, WHEEL_Z) * Rot(0, 90, 0) * Cylinder(
        0.8,
        2.0,
        align=(Align.CENTER, Align.CENTER, Align.MIN)
    )
    return console + wheel + shaft


def cabin_front_x(z: float) -> float:
    """Fore-and-aft position of the raked front wall at height z."""
    head = roof_underside_z(CABIN_FRONT_HEAD) + 0.6
    climb = (z - CABIN_BASE) / (head - CABIN_BASE)
    return CABIN_FRONT_FOOT + climb * (CABIN_FRONT_HEAD - CABIN_FRONT_FOOT)


def cabin_rake_deg() -> float:
    head = roof_underside_z(CABIN_FRONT_HEAD) + 0.6
    return degrees(
        atan2(CABIN_FRONT_FOOT - CABIN_FRONT_HEAD, head - CABIN_BASE)
    )


# --- Roof and chimney ----------------------------------------------------

def build_roof() -> Part:
    """Cambered roof slab, tilted up toward the bow."""
    sag = ROOF_CROWN - ROOF_EDGE
    radius = ((ROOF_WIDTH / 2) ** 2 + sag**2) / (2 * sag)
    slab = extrude(
        RectangleRounded(ROOF_LENGTH, ROOF_WIDTH, ROOF_CORNER),
        ROOF_CROWN + 1.0
    )
    camber = Pos(0, 0, ROOF_CROWN - radius) * Rot(0, 90, 0) * Cylinder(
        radius,
        ROOF_LENGTH + 10.0
    )
    roof = slab & camber
    return Pos(ROOF_X, 0, ROOF_Z) * Rot(0, -ROOF_TILT_DEG, 0) * roof


def roof_underside_z(x: float) -> float:
    return ROOF_Z + (x - ROOF_X) * tan(radians(ROOF_TILT_DEG))


def add_chimney(boat: Part) -> Part:
    """Plumb chimney through the roof with its blind bore."""
    foot = roof_underside_z(CHIMNEY_X) + 0.5
    stack = Pos(CHIMNEY_X, 0, foot) * Cylinder(
        CHIMNEY_OUTER / 2,
        HEIGHT - foot,
        align=(Align.CENTER, Align.CENTER, Align.MIN)
    )
    bore = Pos(CHIMNEY_X, 0, HEIGHT - CHIMNEY_DEPTH) * Cylinder(
        CHIMNEY_INNER / 2,
        CHIMNEY_DEPTH + 1.0,
        align=(Align.CENTER, Align.CENTER, Align.MIN)
    )
    return boat + stack - bore


# --- Deck fittings -------------------------------------------------------

def add_cargo_box(boat: Part) -> Part:
    """Open-topped box on the aft deck, sunk deep into the hull."""
    low = (Align.CENTER, Align.CENTER, Align.MIN)
    walls = Pos(BOX_X, 0, 1.0) * Box(*BOX_OUTER, SHEER_AFT - 1.0, align=low)
    floor = SHEER_AFT - BOX_DEPTH
    pocket = Pos(BOX_X, 0, floor) * Box(*BOX_INNER, BOX_DEPTH + 1.0, align=low)
    return boat + walls - pocket


def add_hawsepipes(boat: Part) -> Part:
    """Flanged blind holes, level and square to the bow in plan.

    The flange is a disc trimmed by a copy of the hull grown outward by
    the flange depth, so it stands evenly proud of the flared side.
    """
    y = hull_side_y(HAWSE_X, HAWSE_Z)
    step = 0.01
    dy_dx = (hull_side_y(HAWSE_X + step, HAWSE_Z) - y) / step
    seat = Plane(origin=(HAWSE_X, y, HAWSE_Z), z_dir=(-dy_dx, 1.0, 0.0))
    skin = loft_waterlines(HULL_LEVELS, inset=-FRAME_DEPTH)
    flange = extrude(seat * Circle(HAWSE_OUTER / 2), 3.0, both=True) & skin
    pipe = extrude(seat * Circle(HAWSE_INNER / 2), -HAWSE_DEPTH)
    pipe += extrude(seat * Circle(HAWSE_INNER / 2), 3.0)
    boat += flange + mirror(flange, Plane.XZ)
    boat -= pipe + mirror(pipe, Plane.XZ)
    return boat


def add_rod_holder(boat: Part) -> Part:
    """Small slanted tube on the aft deck."""
    low = (Align.CENTER, Align.CENTER, Align.MIN)
    seat = Pos(ROD_POS[0], ROD_POS[1], DECK_AFT - 1.5)
    seat = seat * Rot(0, -ROD_LEAN_DEG, 0)
    tube = seat * Cylinder(ROD_OUTER / 2, ROD_HEIGHT + 1.5, align=low)
    bore = seat * Pos(0, 0, 1.0) * Cylinder(
        ROD_INNER / 2,
        ROD_HEIGHT + 2.0,
        align=low
    )
    return boat + tube - bore


# --- Lettering -----------------------------------------------------------

def add_nameplate(boat: Part) -> Part:
    """Raised plate on the transom carrying the name."""
    plate_plane = Plane(
        origin=(stern_x(NAMEPLATE_Z), 0, NAMEPLATE_Z),
        x_dir=(0, -1, 0),
        z_dir=(-1.0, 0, -TRANSOM_RAKE)
    )
    outline = RectangleRounded(*NAMEPLATE_SIZE, 1.0)
    plate = extrude(plate_plane * outline, NAMEPLATE_PROUD)
    plate += extrude(plate_plane * outline, -1.0)
    name = Text(
        NAMEPLATE_TEXT,
        font_size=2.4,
        font=FONT,
        font_style=FontStyle.BOLD
    )
    letters = extrude(
        plate_plane.offset(NAMEPLATE_PROUD - 0.05) * name,
        LETTER_HEIGHT + 0.05
    )
    return boat + plate + letters


def add_bottom_text(boat: Part) -> Part:
    """Recessed lettering on the bottom plate, readable from below."""
    underside = Plane(origin=(25, 0, 0), x_dir=(-1, 0, 0), z_dir=(0, 0, -1))
    mark = Text(
        BOTTOM_TEXT,
        font_size=5.0,
        font=FONT,
        font_style=FontStyle.BOLD
    )
    return boat - extrude(underside * mark, -BOTTOM_TEXT_DEPTH)


# --- Shared helpers ------------------------------------------------------

def xz_prism(points: list[tuple[float, float]], half_width: float) -> Part:
    """Extrude a side-view polygon symmetrically about the centreline."""
    outline = Polyline(*[(x, 0.0, z) for x, z in points], close=True)
    return extrude(Face(outline), amount=half_width, dir=(0, 1, 0), both=True)


# --- Output --------------------------------------------------------------

def report(boat: Part) -> None:
    box = boat.bounding_box()
    solids = len(boat.solids())
    size = f"{box.size.X:.2f} x {box.size.Y:.2f} x {box.size.Z:.2f} mm"
    print(f"Envelope: {size} (target 60 x 31 x 48)")
    print(f"Volume:   {boat.volume / 1000:.2f} cm^3")
    print(f"Solids:   {solids}, valid: {boat.is_valid}")


def export(boat: Part) -> None:
    OUT_DIR.mkdir(exist_ok=True)
    export_step(boat, str(OUT_DIR / 'benchy.step'))
    export_stl(
        boat,
        str(OUT_DIR / 'benchy.stl'),
        tolerance=0.01,
        angular_tolerance=0.1
    )
    print(f"Wrote STEP and STL to {OUT_DIR}")


if __name__ == '__main__':
    main()
