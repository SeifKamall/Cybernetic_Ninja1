"""Ghostrunner-inspired Dharma Tower levels high above a sprawling cyberpunk
megacity—with smooth sloped slide ramps, interior buildings, vertical walljump
elevator shafts, zigzagging rooftop turns, and dynamic moving street gangsters.

Box kinds:
  solid    - wet neon-trimmed megastructure deck    ledge    - climb/vault target (crimson)
  wall     - holographic wallrun billboard (cyan)   goal     - cyber-uplink exit pad (emerald)
  deco     - structural pillars/frames              accent   - neon signage, arches & skybridges
  building - window-lit cyberpunk skyscrapers       guide    - non-solid holographic floor chevrons
  boost    - glowing updraft jump-pad fan
"""
from dataclasses import dataclass, field
import math
import random
from physics import Box, EnemySpec, JumpPad, Laser, Ramp


def box(x0, y0, z0, x1, y1, z1, kind="solid"):
    return Box((min(x0, x1), min(y0, y1), min(z0, z1)),
               (max(x0, x1), max(y0, y1), max(z0, z1)), kind)


def plat(x0, x1, z0, z1, top, kind="solid", thick=1.5):
    return box(x0, top - thick, z0, x1, top, z1, kind)


def guide_strip(x, y, z0, z1, half_w=0.45):
    return box(x - half_w, y, z0, x + half_w, y + 0.03, z1, "guide")


def guide_strip_x(x0, x1, y, z, half_w=0.45):
    return box(x0, y, z - half_w, x1, y + 0.03, z + half_w, "guide")


def slide_gate(x0, x1, y_top, z0, z1, clearance=1.14, bar_h=1.8):
    y0 = y_top + clearance
    return [
        box(x0, y0, z0, x1, y0 + bar_h, z1, "accent"),
        box(x0 - 0.45, y_top, z0, x0, y0 + bar_h, z1, "deco"),
        box(x1, y_top, z0, x1 + 0.45, y0 + bar_h, z1, "deco"),
    ]


def slide_gate_x(x0, x1, y_top, z0, z1, clearance=1.14, bar_h=1.8):
    y0 = y_top + clearance
    return [
        box(x0, y0, z0, x1, y0 + bar_h, z1, "accent"),
        box(x0, y_top, z0 - 0.45, x1, y0 + bar_h, z0, "deco"),
        box(x0, y_top, z1, x1, y0 + bar_h, z1 + 0.45, "deco"),
    ]


def building_hall(x0, x1, z0, z1, y_floor, height=6.4, open_sides=()):
    """Cyberpunk interior building atrium (floor, ceiling, glowing ribs, side walls)."""
    out = [
        plat(x0, x1, z0, z1, y_floor, "solid", thick=1.6),
        box(x0 - 0.6, y_floor + height, z0 - 0.6, x1 + 0.6, y_floor + height + 1.2, z1 + 0.6, "deco"),
        box(x0 - 0.7, y_floor + height + 1.1, z0 - 0.7, x1 + 0.7, y_floor + height + 1.5, z1 + 0.7, "accent"),
    ]
    if "-x" not in open_sides:
        out.append(box(x0 - 0.8, y_floor, z0, x0, y_floor + height, z1, "building"))
    if "+x" not in open_sides:
        out.append(box(x1, y_floor, z0, x1 + 0.8, y_floor + height, z1, "building"))
    if "-z" not in open_sides:
        out.append(box(x0, y_floor, z0 - 0.8, x1, y_floor + height, z0, "building"))
    if "+z" not in open_sides:
        out.append(box(x0, y_floor, z1, x1, y_floor + height, z1 + 0.8, "building"))
    zc = (z0 + z1) * 0.5
    out.append(box(x0 + 0.8, y_floor + height - 0.25, zc - 0.4, x1 - 0.8, y_floor + height, zc + 0.4, "accent"))
    return out


def walljump_shaft(cx, cz, y_bot, y_top, gap=4.4, depth=6.4, axis="x"):
    """Silky-smooth Ghostrunner vertical walljump elevator shaft with twin parallel
    holographic walls + updraft starter fan at the base.
    """
    half = gap * 0.5
    out = []
    if axis == "x":
        out.append(box(cx - half - 0.7, y_bot - 1.0, cz - depth / 2, cx - half, y_top + 0.8, cz + depth / 2, "wall"))
        out.append(box(cx + half, y_bot - 1.0, cz - depth / 2, cx + half + 0.7, y_top + 0.8, cz + depth / 2, "wall"))
        out.append(box(cx - half - 0.7, y_bot - 1.0, cz - depth / 2 - 0.7,
                       cx + half + 0.7, y_top - 0.2, cz - depth / 2, "deco"))
        out.append(box(cx - half, y_top - 1.4, cz - depth / 2 - 0.1,
                       cx + half, y_top, cz - depth / 2 + 0.7, "ledge"))
    else:
        out.append(box(cx - depth / 2, y_bot - 1.0, cz - half - 0.7, cx + depth / 2, y_top + 0.8, cz - half, "wall"))
        out.append(box(cx - depth / 2, y_bot - 1.0, cz + half, cx + depth / 2, y_top + 0.8, cz + half + 0.7, "wall"))
    out.append(plat(cx - half - 0.5, cx + half + 0.5, cz - depth / 2, cz + depth / 2, y_bot, "solid", thick=1.5))
    pad_vis, pad_trig = make_jumppad(cx - 1.4, cx + 1.4, cz - 1.4, cz + 1.4, y_bot, vy=13.0, fwd=0.8)
    out.append(pad_vis)
    return out, pad_trig


def make_jumppad(x0, x1, z0, z1, top, vy=15.0, fwd=2.5):
    vis = box(x0, top, z0, x1, top + 0.14, z1, "boost")
    trig = box(x0, top, z0, x1, top + 1.1, z1, "checkpoint")
    return vis, JumpPad(trig, boost_vy=vy, boost_fwd=fwd)


def build_cityscape(z_start, z_end, floor_y=-125.0, seed=101, x_min=-14.0, x_max=14.0):
    """Generate a dizzyingly tall, 360-degree cyberpunk megacity plunging 120+ meters
    below the player's rooftops so you feel hundreds of stories high in Dharma Tower!
    """
    rng = random.Random(seed)
    out = []

    # Layer 1: Near-field skyscrapers plunging deep into the city abyss below
    z = z_start + 18.0
    while z > z_end - 25.0:
        for side in (-1, 1):
            w = rng.uniform(8.0, 14.5)
            d = rng.uniform(10.0, 16.5)
            h_top = rng.uniform(26.0, 68.0)
            edge = x_min if side < 0 else x_max
            cx = edge + side * (5.5 + w * 0.5 + rng.uniform(0.0, 8.0))
            out.append(box(cx - w / 2, floor_y, z - d / 2, cx + w / 2, h_top, z + d / 2, "building"))
            out.append(box(cx - w / 2 - 0.25, h_top - 0.9, z - d / 2 - 0.25,
                           cx + w / 2 + 0.25, h_top + 0.2, z + d / 2 + 0.25, "accent"))
            if rng.random() < 0.45:
                sign_y = rng.uniform(6.0, h_top - 6.0)
                face_x = cx - side * (w / 2 + 0.35)
                out.append(box(face_x - 0.2, sign_y, z - 2.4, face_x + 0.2, sign_y + 6.5, z + 2.4, "accent"))
        # Occasional high overhead sky-bridge spanning above the district
        if rng.random() < 0.26 and z < z_start - 10.0:
            by = rng.uniform(32.0, 46.0)
            out.append(box(x_min - 8.0, by, z - 1.6, x_max + 8.0, by + 2.2, z + 1.6, "deco"))
            out.append(box(x_min - 8.0, by + 2.1, z - 1.75, x_max + 8.0, by + 2.55, z + 1.75, "accent"))
        z -= rng.uniform(14.0, 21.0)

    # Layer 2: Colossal mid-field & far-field Dharma megastructures
    z = z_start + 35.0
    while z > z_end - 55.0:
        for side in (-1, 1):
            w = rng.uniform(15.0, 25.0)
            d = rng.uniform(16.0, 28.0)
            h_top = rng.uniform(62.0, 138.0)
            edge = x_min if side < 0 else x_max
            cx = edge + side * (26.0 + rng.uniform(0.0, 34.0))
            out.append(box(cx - w / 2, floor_y - 30.0, z - d / 2, cx + w / 2, h_top, z + d / 2, "building"))
            out.append(box(cx - w / 2 - 0.4, h_top - 1.4, z - d / 2 - 0.4,
                           cx + w / 2 + 0.4, h_top + 0.3, z + d / 2 + 0.4, "accent"))
        z -= rng.uniform(24.0, 34.0)

    # Layer 3: Lower-city rooftop spires way below the player (y = -28..-55) for insane altitude depth!
    z = z_start + 10.0
    while z > z_end - 20.0:
        lx = rng.uniform(x_min + 2.0, x_max - 2.0)
        lw = rng.uniform(7.0, 13.0)
        ld = rng.uniform(7.0, 13.0)
        ltop = rng.uniform(-52.0, -26.0)
        out.append(box(lx - lw / 2, floor_y - 25.0, z - ld / 2, lx + lw / 2, ltop, z + ld / 2, "building"))
        out.append(box(lx - lw / 2 - 0.2, ltop - 0.7, z - ld / 2 - 0.2,
                       lx + lw / 2 + 0.2, ltop + 0.2, z + ld / 2 + 0.2, "accent"))
        z -= rng.uniform(16.0, 26.0)

    # Layer 4: Horizon wall of mega-towers behind spawn (+Z) and past the finish (-Z)
    x_lo = int(x_min - 80)
    x_hi = int(x_max + 85)
    for x in range(x_lo, x_hi, 22):
        w = rng.uniform(14.0, 22.0)
        h_top = rng.uniform(72.0, 148.0)
        zz = z_end - rng.uniform(42.0, 78.0)
        out.append(box(x - w / 2, floor_y - 25.0, zz - 12.0, x + w / 2, h_top, zz + 12.0, "building"))
        out.append(box(x - w / 2, h_top - 1.5, zz - 12.2, x + w / 2, h_top + 0.4, zz + 12.2, "accent"))
        h_back = rng.uniform(58.0, 118.0)
        zb = z_start + rng.uniform(32.0, 62.0)
        out.append(box(x - w / 2, floor_y - 25.0, zb - 10.0, x + w / 2, h_back, zb + 10.0, "building"))

    return out


# Neon street-gangster jacket palette
JACKET_CRIMSON = (0.86, 0.14, 0.28)
JACKET_AMBER = (0.94, 0.48, 0.10)
JACKET_VIOLET = (0.62, 0.16, 0.88)
JACKET_TEAL = (0.08, 0.72, 0.68)


@dataclass
class Theme:
    sky_top: tuple
    sky_horizon: tuple
    sun_color: tuple
    fog_color: tuple
    light_dir: tuple
    fog_density: float
    palette: dict


@dataclass
class TutorialStep:
    event: str
    action: str
    text: str
    pass_z: float = None


@dataclass
class Level:
    name: str
    subtitle: str
    spawn: tuple
    spawn_yaw: float
    boxes: list
    anchors: list = field(default_factory=list)
    checkpoints: list = field(default_factory=list)
    tutorial: list = field(default_factory=list)
    enemies: list = field(default_factory=list)
    lasers: list = field(default_factory=list)
    jump_pads: list = field(default_factory=list)
    ramps: list = field(default_factory=list)
    kill_y: float = -24.0
    sky: tuple = (0.10, 0.14, 0.24)
    theme: Theme = None


def _cp(x0, x1, z0, z1, top, spawn_z=None, spawn_x=None, spawn_yaw=0.0):
    trig = box(x0, top, z0, x1, top + 4.0, z1, "checkpoint")
    sx = (x0 + x1) * 0.5 if spawn_x is None else spawn_x
    sz = (z0 + z1) * 0.5 if spawn_z is None else spawn_z
    return (trig, (sx, top + 0.01, sz), spawn_yaw)


# --------------------------------------------------------------------------
# Cyberpunk Dharma Tower Themes
# --------------------------------------------------------------------------
THEME_AWAKENING = Theme(
    sky_top=(0.05, 0.10, 0.24),
    sky_horizon=(0.18, 0.46, 0.68),
    sun_color=(0.55, 0.94, 1.00),
    fog_color=(0.12, 0.26, 0.44),
    light_dir=(0.45, 0.80, 0.38),
    fog_density=0.0044,
    palette={
        "solid":    ((0.20, 0.24, 0.32), (0.08, 0.88, 1.00), 0.04),
        "ledge":    ((0.26, 0.22, 0.30), (1.00, 0.20, 0.30), 0.12),
        "wall":     ((0.04, 0.62, 0.96), (0.76, 0.98, 1.00), 0.36),
        "goal":     ((0.10, 1.00, 0.56), (0.90, 1.00, 0.96), 0.85),
        "deco":     ((0.11, 0.14, 0.22), (0.12, 0.68, 0.92), 0.04),
        "accent":   ((0.14, 0.16, 0.26), (1.00, 0.42, 0.18), 0.32),
        "building": ((0.09, 0.12, 0.19), (0.20, 0.86, 1.00), 0.02),
        "guide":    ((0.08, 0.94, 1.00), (0.88, 1.00, 1.00), 0.88),
        "boost":    ((0.06, 0.95, 0.86), (0.90, 1.00, 1.00), 0.95),
    },
)

THEME_NEON_SLUMS = Theme(
    sky_top=(0.06, 0.04, 0.18),
    sky_horizon=(0.56, 0.14, 0.42),
    sun_color=(1.00, 0.48, 0.66),
    fog_color=(0.24, 0.08, 0.26),
    light_dir=(0.52, 0.72, -0.45),
    fog_density=0.0045,
    palette={
        "solid":    ((0.16, 0.17, 0.25), (1.00, 0.26, 0.62), 0.05),
        "ledge":    ((0.25, 0.18, 0.28), (1.00, 0.18, 0.24), 0.14),
        "wall":     ((0.04, 0.76, 0.96), (0.82, 1.00, 1.00), 0.40),
        "goal":     ((0.12, 1.00, 0.56), (0.92, 1.00, 0.96), 0.88),
        "deco":     ((0.09, 0.09, 0.18), (0.98, 0.24, 0.66), 0.06),
        "accent":   ((0.13, 0.12, 0.22), (0.10, 0.94, 0.96), 0.34),
        "building": ((0.08, 0.07, 0.15), (1.00, 0.32, 0.72), 0.02),
        "guide":    ((1.00, 0.76, 0.14), (1.00, 0.96, 0.72), 0.90),
        "boost":    ((0.06, 0.98, 0.88), (0.92, 1.00, 1.00), 0.98),
    },
)

THEME_DHARMA_CORE = Theme(
    sky_top=(0.02, 0.07, 0.14),
    sky_horizon=(0.06, 0.38, 0.46),
    sun_color=(0.35, 1.00, 0.92),
    fog_color=(0.05, 0.20, 0.28),
    light_dir=(-0.45, 0.80, 0.40),
    fog_density=0.0043,
    palette={
        "solid":    ((0.14, 0.20, 0.26), (0.08, 0.96, 0.86), 0.05),
        "ledge":    ((0.22, 0.18, 0.24), (1.00, 0.22, 0.32), 0.14),
        "wall":     ((0.10, 0.56, 1.00), (0.80, 0.98, 1.00), 0.42),
        "goal":     ((0.14, 1.00, 0.54), (0.92, 1.00, 0.96), 0.88),
        "deco":     ((0.08, 0.12, 0.18), (0.08, 0.88, 0.80), 0.05),
        "accent":   ((0.12, 0.16, 0.22), (1.00, 0.68, 0.14), 0.32),
        "building": ((0.06, 0.10, 0.15), (0.12, 0.94, 0.86), 0.02),
        "guide":    ((0.08, 0.98, 0.88), (0.86, 1.00, 1.00), 0.92),
        "boost":    ((0.12, 0.98, 0.94), (0.92, 1.00, 1.00), 1.00),
    },
)

THEME_CYBERVOID = Theme(
    sky_top=(0.08, 0.05, 0.20),
    sky_horizon=(0.94, 0.52, 0.24),
    sun_color=(1.00, 0.86, 0.44),
    fog_color=(0.40, 0.20, 0.24),
    light_dir=(0.50, 0.76, 0.42),
    fog_density=0.0040,
    palette={
        "solid":    ((0.22, 0.22, 0.28), (1.00, 0.72, 0.16), 0.04),
        "ledge":    ((0.28, 0.20, 0.24), (1.00, 0.18, 0.22), 0.14),
        "wall":     ((0.04, 0.72, 0.96), (0.80, 1.00, 1.00), 0.40),
        "goal":     ((0.14, 1.00, 0.54), (0.92, 1.00, 0.96), 0.88),
        "deco":     ((0.14, 0.12, 0.22), (1.00, 0.56, 0.18), 0.05),
        "accent":   ((0.18, 0.16, 0.26), (0.12, 0.94, 0.96), 0.32),
        "building": ((0.11, 0.09, 0.18), (1.00, 0.72, 0.24), 0.02),
        "guide":    ((1.00, 0.78, 0.16), (1.00, 0.96, 0.72), 0.90),
        "boost":    ((0.08, 0.98, 0.92), (0.92, 1.00, 1.00), 1.00),
    },
)

THEME_ARCHITECT = Theme(
    sky_top=(0.12, 0.02, 0.10),
    sky_horizon=(0.86, 0.12, 0.22),
    sun_color=(1.00, 0.44, 0.32),
    fog_color=(0.34, 0.06, 0.14),
    light_dir=(0.45, 0.74, -0.50),
    fog_density=0.0043,
    palette={
        "solid":    ((0.15, 0.14, 0.20), (1.00, 0.22, 0.28), 0.06),
        "ledge":    ((0.26, 0.16, 0.20), (1.00, 0.78, 0.16), 0.16),
        "wall":     ((0.06, 0.82, 1.00), (0.86, 1.00, 1.00), 0.44),
        "goal":     ((0.14, 1.00, 0.56), (0.92, 1.00, 0.96), 0.92),
        "deco":     ((0.09, 0.07, 0.13), (1.00, 0.18, 0.28), 0.06),
        "accent":   ((0.14, 0.10, 0.18), (0.10, 0.96, 1.00), 0.34),
        "building": ((0.08, 0.05, 0.11), (1.00, 0.24, 0.32), 0.02),
        "guide":    ((0.10, 0.96, 1.00), (0.90, 1.00, 1.00), 0.94),
        "boost":    ((0.10, 0.98, 0.94), (0.92, 1.00, 1.00), 1.00),
    },
)


# --------------------------------------------------------------------------
# Level 1 - Tutorial (Awakening: JARVIS teaches blade, shuriken & slide ramp)
# --------------------------------------------------------------------------
def level_1():
    ramps = [
        Ramp(-3.5, 6.5, -200.0, -214.0, 2.0, -5.0, axis="z"),
    ]
    b = [
        plat(-3.2, 3.2, 2, -22, 0),
        guide_strip(0, 0, -4, -20),
        plat(-3.2, 3.2, -25, -45, 0),
        guide_strip(0, 0, -26, -44),
        box(-3.2, 0, -32, 3.2, 1.0, -33, "ledge"),
        plat(-3.2, 3.2, -45, -70, 2.2, "ledge", 3.2),
        guide_strip(0, 2.2, -47, -69),
        *slide_gate(-3.2, 3.2, 2.2, -55, -58, clearance=1.14, bar_h=1.8),
        plat(-3.2, 4.0, -79, -100, 2.2, "solid", 3.2),
        guide_strip(0.4, 2.2, -80, -98),
        box(4.0, -3, -94, 5.0, 9.5, -118, "wall"),
        plat(-4.0, 4.0, -114, -130, 1.0),
        guide_strip(0, 1.0, -116, -129),
        box(-5.0, -4, -126, -4.0, 10, -150, "wall"),
        plat(0, 9.0, -140, -158, 1.5),
        guide_strip(4.0, 1.5, -142, -157),
        plat(-3.5, 6.5, -176, -200, 2.0),
        guide_strip(1.5, 2.0, -178, -198),
        plat(-5.5, 6.5, -214, -236, -5.0),
        guide_strip(0.5, -5.0, -216, -228),
        box(-1.8, -5.0, -229, 2.2, -4.7, -233.0, "goal"),
        *build_cityscape(10, -245, floor_y=-125.0, seed=101, x_min=-12.0, x_max=14.0),
    ]
    anchors = [(4.0, 10.0, -168.0)]
    enemies = [
        EnemySpec((1.5, 2.0, -194.0), "goon", jacket=JACKET_CRIMSON),
    ]
    cps = [
        _cp(-3.2, 3.2, -25, -30, 0, -27),
        _cp(-3.2, 3.2, -46, -52, 2.2, -48),
        _cp(-3.2, 4.0, -80, -90, 2.2, -83),
        _cp(-4.0, 4.0, -115, -122, 1.0, -117),
        _cp(0, 9.0, -141, -150, 1.5, -144),
        _cp(-3.5, 6.5, -177, -183, 2.0, -179),
    ]
    steps = [
        TutorialStep("look", "look", "Use {key} to look around."),
        TutorialStep("move", "move", "Use {key} to sprint forward."),
        TutorialStep("jump", "jump", "Press {key} to jump the gap.", pass_z=-26),
        TutorialStep("slide", "crouch", "Sprint and press {key} to slide under the gate.", pass_z=-59),
        TutorialStep("dash", "dash", "Jump and tap {key} to dash, or hold mid-air for Sensory Boost.", pass_z=-80),
        TutorialStep("wallrun", "", "Jump onto the glowing blue wall to wallrun & walljump.", pass_z=-116),
        TutorialStep("grapple", "grapple", "Aim at the yellow anchor and hold {key} to grapple.", pass_z=-177),
        TutorialStep("kill|slash|shuriken", "slash", "Slice ({key}) or throw a Cyber-Shuriken [G / V] at the gangster!", pass_z=-201),
        TutorialStep("finish", "", "Slide down the smooth ramp and reach the emerald cyber-uplink!"),
    ]
    return Level("1  Tutorial", "Awakening — Master blade, shuriken & flow", (0, 0.01, -2), 0.0, b,
                 anchors, cps, steps, enemies=enemies, ramps=ramps, kill_y=-24,
                 sky=THEME_AWAKENING.sky_horizon, theme=THEME_AWAKENING)


# --------------------------------------------------------------------------
# Level 2 - Rooftops (High-altitude zigzag, smooth slide ramp into building,
#                     vertical walljump shaft & rooftop showdown)
# --------------------------------------------------------------------------
def level_2():
    shaft_boxes, shaft_pad = walljump_shaft(cx=28.0, cz=-92.0, y_bot=-5.0, y_top=2.5, gap=4.4, depth=6.4, axis="x")
    ramps = [
        Ramp(24.0, 32.0, -37.0, -56.0, 1.0, -5.0, axis="z"),
    ]
    b = [
        # Segment A: High-altitude opening rooftop sprint (-Z)
        plat(-4.0, 4.0, 4, -22, 0.0),
        guide_strip(0, 0.0, -2, -20),
        box(-4.0, 0.0, -12, 4.0, 1.0, -13, "ledge"),
        # Corner rooftop plaza -> ZIGZAG RIGHT (+X)
        plat(-4.0, 7.0, -26, -38, 0.5),
        guide_strip(0, 0.5, -27, -33),
        guide_strip_x(0.0, 6.5, 0.5, -32.0),
        # Segment B: Wallrun billboard across sky-gap (+X)
        box(7.0, -6.0, -37.2, 23.0, 8.5, -36.2, "wall"),
        plat(20.0, 34.0, -37.0, -26.0, 1.0),
        guide_strip_x(21.0, 30.0, 1.0, -31.5),
        guide_strip(28.0, 1.0, -31.5, -36.5),
        # Segment C: Smooth Sloped Slide Ramp (-Z) plunging straight into Gangster Building!
        *slide_gate(24.0, 32.0, -5.0, -56.0, -58.0, clearance=1.22, bar_h=2.8),
        *building_hall(22.0, 34.0, -88.0, -56.0, y_floor=-5.0, height=6.5, open_sides=("-z", "+z")),
        guide_strip(28.0, -5.0, -57.0, -87.0),
        # Segment D: Smooth Vertical Walljump Elevator Shaft (-5.0 -> +2.5)
        *shaft_boxes,
        plat(22.0, 34.0, -106.0, -95.2, 2.5, "ledge", 3.5),
        guide_strip(28.0, 2.5, -96.0, -101.0),
        guide_strip_x(23.0, 28.0, 2.5, -101.0),
        # Segment E: Zigzag LEFT (-X) grapple swing across the skyscraper canyon!
        plat(-4.0, 8.0, -107.0, -95.0, 3.0),
        guide_strip_x(-1.0, 7.0, 3.0, -101.0),
        guide_strip(0.0, 3.0, -101.0, -106.5),
        # Segment F: Final rooftop sprint (-Z) to emerald Cyber-Uplink
        plat(-4.5, 4.5, -107.0, -138.0, 3.0),
        guide_strip(0.0, 3.0, -108.0, -131.0),
        *slide_gate(-4.5, 4.5, 3.0, -116.0, -118.5, clearance=1.15, bar_h=2.0),
        box(-2.0, 3.0, -132.0, 2.0, 3.3, -136.0, "goal"),
        *build_cityscape(14, -155, floor_y=-125.0, seed=202, x_min=-14.0, x_max=42.0),
    ]
    anchors = [(15.0, 11.2, -101.0)]
    enemies = [
        EnemySpec((2.0, 0.5, -32.0), "goon", yaw=-math.pi / 2, jacket=JACKET_CRIMSON),
        EnemySpec((28.0, 1.0, -32.0), "gangster", yaw=math.pi / 2, jacket=JACKET_VIOLET),
        EnemySpec((26.0, -5.0, -69.0), "goon", jacket=JACKET_AMBER),
        EnemySpec((30.0, -5.0, -79.0), "gangster", jacket=JACKET_CRIMSON),
        EnemySpec((2.5, 3.0, -101.0), "goon", yaw=math.pi / 2, jacket=JACKET_TEAL),
        EnemySpec((-1.6, 3.0, -126.0), "gangster", jacket=JACKET_CRIMSON),
        EnemySpec((1.6, 3.0, -126.0), "gangster", jacket=JACKET_VIOLET),
    ]
    lasers = [
        Laser((22.0, -3.7, -74.0), (34.0, -3.7, -74.0), move_axis=(0.0, 0.55, 0.0), move_speed=2.6),
    ]
    cps = [
        _cp(22.0, 33.0, -36.0, -27.0, 1.0, spawn_x=28.0, spawn_z=-32.0, spawn_yaw=0.0),
        _cp(23.0, 33.0, -87.0, -81.0, -5.0, spawn_x=28.0, spawn_z=-84.0, spawn_yaw=0.0),
        _cp(23.0, 33.0, -105.0, -97.0, 2.5, spawn_x=28.0, spawn_z=-101.0, spawn_yaw=-math.pi / 2),
        _cp(-3.5, 7.5, -106.0, -96.0, 3.0, spawn_x=0.0, spawn_z=-102.0, spawn_yaw=0.0),
    ]
    return Level("2  Rooftops", "High-rise zigzag, smooth slide-in & shaft climb", (0, 0.01, -2), 0.0, b,
                 anchors, cps, enemies=enemies, lasers=lasers, jump_pads=[shaft_pad], ramps=ramps,
                 kill_y=-24, sky=THEME_NEON_SLUMS.sky_horizon, theme=THEME_NEON_SLUMS)


# --------------------------------------------------------------------------
# Level 3 - Dharma Core (S-Curve Zigzag, Smooth X-Slide into Server Building)
# --------------------------------------------------------------------------
def level_3():
    shaft_boxes, shaft_pad = walljump_shaft(cx=-24.0, cz=-100.0, y_bot=-6.0, y_top=2.0, gap=4.4, depth=6.4, axis="x")
    ramps = [
        Ramp(-8.0, -20.0, -44.0, -36.0, 0.5, -6.0, axis="x"),
    ]
    b = [
        plat(-3.8, 3.8, 4, -20, 0.0),
        guide_strip(0, 0.0, -2, -18),
        box(3.8, -8, -18, 4.8, 9.5, -36, "wall"),
        plat(-8.0, 4.2, -34, -46, 0.5),
        guide_strip(0.0, 0.5, -35, -40),
        guide_strip_x(-7.5, 0.0, 0.5, -40.0),
        # Smooth X-axis Slide Ramp plunging LEFT into Dharma Server Building!
        *slide_gate_x(-20.0, -21.8, -6.0, -44.0, -36.0, clearance=1.22, bar_h=2.8),
        *building_hall(-30.0, -18.0, -96.0, -35.0, y_floor=-6.0, height=6.8, open_sides=("+x", "-z")),
        guide_strip_x(-24.0, -19.0, -6.0, -40.0),
        guide_strip(-24.0, -6.0, -40.0, -94.0),
        box(-30.0, -6.0, -66.0, -18.0, -5.0, -67.0, "ledge"),
        *shaft_boxes,
        plat(-30.0, -18.0, -114.0, -103.2, 2.0, "ledge", 3.5),
        guide_strip(-24.0, 2.0, -104.0, -109.0),
        guide_strip_x(-24.0, -18.5, 2.0, -109.0),
        plat(-4.0, 4.0, -113.5, -104.5, 2.5),
        plat(16.0, 28.0, -115.0, -103.0, 3.0),
        guide_strip_x(17.0, 22.0, 3.0, -109.0),
        guide_strip(22.0, 3.0, -109.0, -114.5),
        box(26.5, -8, -114, 27.5, 11.5, -134, "wall"),
        box(16.5, -8, -130, 17.5, 12.0, -150, "wall"),
        plat(16.5, 27.5, -148.0, -182.0, 3.5),
        guide_strip(22.0, 3.5, -150.0, -174.0),
        *slide_gate(16.5, 27.5, 3.5, -158.0, -160.5, clearance=1.15, bar_h=2.0),
        box(19.8, 3.5, -175.0, 24.2, 3.8, -179.0, "goal"),
        *build_cityscape(14, -195, floor_y=-125.0, seed=303, x_min=-38.0, x_max=36.0),
    ]
    anchors = [
        (-11.0, 10.5, -109.0),
        (10.0, 11.2, -109.0),
    ]
    enemies = [
        EnemySpec((-4.0, 0.5, -40.0), "goon", yaw=math.pi / 2, jacket=JACKET_TEAL),
        EnemySpec((-24.0, -6.0, -56.0), "goon", jacket=JACKET_CRIMSON),
        EnemySpec((-26.0, -6.0, -80.0), "shield", jacket=JACKET_TEAL),
        EnemySpec((-22.0, -6.0, -80.0), "gangster", jacket=JACKET_AMBER),
        EnemySpec((0.0, 2.5, -109.0), "gangster", yaw=-math.pi / 2, jacket=JACKET_CRIMSON),
        EnemySpec((22.0, 3.0, -109.0), "goon", yaw=-math.pi / 2, jacket=JACKET_TEAL),
        EnemySpec((20.0, 3.5, -169.0), "gangster", jacket=JACKET_CRIMSON),
        EnemySpec((24.0, 3.5, -169.0), "gangster", jacket=JACKET_VIOLET),
    ]
    lasers = [
        Laser((-30.0, -4.6, -72.0), (-18.0, -4.6, -72.0), move_axis=(0.0, 0.65, 0.0), move_speed=2.8),
        Laser((16.5, 4.9, -165.0), (27.5, 4.9, -165.0), move_axis=(0.0, 0.60, 0.0), move_speed=3.0),
    ]
    cps = [
        _cp(-7.5, 3.5, -45.0, -35.0, 0.5, spawn_x=-2.0, spawn_z=-40.0, spawn_yaw=-math.pi / 2),
        _cp(-29.0, -19.0, -95.0, -89.0, -6.0, spawn_x=-24.0, spawn_z=-92.0, spawn_yaw=0.0),
        _cp(-29.0, -19.0, -113.0, -104.0, 2.0, spawn_x=-24.0, spawn_z=-109.0, spawn_yaw=math.pi / 2),
        _cp(17.0, 27.0, -114.0, -104.0, 3.0, spawn_x=22.0, spawn_z=-109.0, spawn_yaw=0.0),
    ]
    return Level("3  Dharma Core", "S-curve zigzag, server raid & elevator climb", (0, 0.01, -2), 0.0, b,
                 anchors, cps, enemies=enemies, lasers=lasers, jump_pads=[shaft_pad], ramps=ramps,
                 kill_y=-24, sky=THEME_DHARMA_CORE.sky_horizon, theme=THEME_DHARMA_CORE)


# --------------------------------------------------------------------------
# Level 4 - Cybervoid Spire (High-Rise Shaft Climb & Smooth Penthouse Ramp)
# --------------------------------------------------------------------------
def level_4():
    pad1_vis, pad1_trig = make_jumppad(-1.6, 1.6, -34, -37, 2.0, vy=14.8, fwd=3.0)
    shaft_boxes, shaft_pad = walljump_shaft(cx=24.0, cz=-58.0, y_bot=6.5, y_top=14.0, gap=4.4, depth=6.4, axis="x")
    ramps = [
        Ramp(20.0, 28.0, -76.0, -96.0, 14.0, 6.0, axis="z"),
    ]
    b = [
        plat(-4.0, 4.0, 4, -18, 0.0),
        guide_strip(0, 0.0, -2, -17),
        plat(-4.0, 4.0, -18, -39, 2.0, "ledge", 3.5),
        guide_strip(0, 2.0, -19, -33),
        pad1_vis,
        plat(-4.0, 6.0, -45, -62, 6.5),
        guide_strip(0.0, 6.5, -46, -58),
        guide_strip_x(0.0, 5.5, 6.5, -58.0),
        box(6.0, 2.0, -63.0, 22.0, 15.0, -62.0, "wall"),
        *shaft_boxes,
        plat(18.0, 30.0, -76.0, -61.2, 14.0, "ledge", 3.5),
        guide_strip(24.0, 14.0, -62.0, -75.0),
        *building_hall(18.0, 30.0, -126.0, -96.0, y_floor=6.0, height=6.6, open_sides=("-z", "+z", "-x")),
        guide_strip(24.0, 6.0, -97.0, -118.0),
        guide_strip_x(18.5, 24.0, 6.0, -118.0),
        plat(-6.0, 6.0, -125.0, -111.0, 7.5),
        guide_strip_x(-2.0, 5.5, 7.5, -118.0),
        guide_strip(0.0, 7.5, -118.0, -124.5),
        plat(-5.0, 5.0, -125.0, -158.0, 7.5),
        guide_strip(0.0, 7.5, -126.0, -150.0),
        *slide_gate(-5.0, 5.0, 7.5, -134.0, -136.5, clearance=1.15, bar_h=2.0),
        box(-2.2, 7.5, -151.0, 2.2, 7.8, -155.0, "goal"),
        *build_cityscape(14, -175, floor_y=-125.0, seed=404, x_min=-16.0, x_max=38.0),
    ]
    anchors = [(11.0, 15.0, -118.0)]
    enemies = [
        EnemySpec((0.0, 2.0, -28.0), "goon", jacket=JACKET_AMBER),
        EnemySpec((2.5, 6.5, -58.0), "gangster", yaw=-math.pi / 2, jacket=JACKET_CRIMSON),
        EnemySpec((22.0, 6.0, -108.0), "goon", jacket=JACKET_VIOLET),
        EnemySpec((26.0, 6.0, -114.0), "shield", jacket=JACKET_TEAL),
        EnemySpec((0.0, 7.5, -118.0), "gangster", yaw=math.pi / 2, jacket=JACKET_TEAL),
        EnemySpec((-2.2, 7.5, -145.0), "gangster", jacket=JACKET_CRIMSON),
        EnemySpec((2.2, 7.5, -145.0), "gangster", jacket=JACKET_VIOLET),
    ]
    lasers = [
        Laser((18.0, 7.4, -103.0), (30.0, 7.4, -103.0), move_axis=(0.0, 0.65, 0.0), move_speed=2.9),
        Laser((-5.0, 8.9, -141.0), (5.0, 8.9, -141.0), move_axis=(0.0, 0.60, 0.0), move_speed=3.1),
    ]
    cps = [
        _cp(-3.5, 5.5, -61.0, -52.0, 6.5, spawn_x=0.0, spawn_z=-58.0, spawn_yaw=math.pi / 2),
        _cp(19.0, 29.0, -75.0, -65.0, 14.0, spawn_x=24.0, spawn_z=-70.0, spawn_yaw=0.0),
        _cp(19.0, 29.0, -124.0, -114.0, 6.0, spawn_x=24.0, spawn_z=-118.0, spawn_yaw=-math.pi / 2),
        _cp(-5.0, 5.0, -124.0, -113.0, 7.5, spawn_x=0.0, spawn_z=-118.0, spawn_yaw=0.0),
    ]
    return Level("4  Cybervoid Spire", "High-rise shaft climb & smooth penthouse ramp", (0, 0.01, -2), 0.0, b,
                 anchors, cps, enemies=enemies, lasers=lasers, jump_pads=[pad1_trig, shaft_pad], ramps=ramps,
                 kill_y=-24, sky=THEME_CYBERVOID.sky_horizon, theme=THEME_CYBERVOID)


# --------------------------------------------------------------------------
# Level 5 - The Architect (Sky-High Multi-Turn Dharma Tower Gauntlet!)
# --------------------------------------------------------------------------
def level_5():
    shaft_boxes, shaft_pad = walljump_shaft(cx=-26.0, cz=-106.0, y_bot=-6.5, y_top=2.5, gap=4.4, depth=6.4, axis="x")
    pad_vis, pad_trig = make_jumppad(22.0, 26.0, -146.0, -149.0, 4.0, vy=14.2, fwd=3.5)
    ramps = [
        Ramp(-8.0, -21.0, -62.0, -54.0, 1.0, -6.5, axis="x"),
    ]
    b = [
        plat(-4.0, 4.0, 4, -22, 0.0),
        guide_strip(0, 0.0, -2, -20),
        *slide_gate(-4.0, 4.0, 0.0, -13, -15.5, clearance=1.15, bar_h=2.0),
        box(3.6, -10, -21, 4.6, 10.5, -40, "wall"),
        box(-4.6, -10, -36, -3.6, 11.0, -54, "wall"),
        plat(-8.0, 4.5, -52, -64, 1.0),
        guide_strip(0.0, 1.0, -53, -58),
        guide_strip_x(-7.5, 0.0, 1.0, -58.0),
        *slide_gate_x(-21.0, -22.8, -6.5, -62.0, -54.0, clearance=1.20, bar_h=2.8),
        *building_hall(-32.0, -20.0, -102.0, -53.0, y_floor=-6.5, height=7.0, open_sides=("+x", "-z")),
        guide_strip_x(-26.0, -21.0, -6.5, -58.0),
        guide_strip(-26.0, -6.5, -58.0, -100.0),
        box(-32.0, -6.5, -76.0, -20.0, -5.5, -77.0, "ledge"),
        *shaft_boxes,
        plat(-32.0, -20.0, -122.0, -109.2, 2.5, "ledge", 3.5),
        guide_strip(-26.0, 2.5, -110.0, -116.0),
        guide_strip_x(-26.0, -20.5, 2.5, -116.0),
        plat(-4.0, 4.0, -120.5, -111.5, 3.0),
        plat(18.0, 30.0, -123.0, -110.0, 4.0),
        guide_strip_x(19.0, 24.0, 4.0, -116.0),
        guide_strip(24.0, 4.0, -116.0, -122.5),
        plat(19.0, 29.0, -123.0, -151.0, 4.0),
        guide_strip(24.0, 4.0, -124.0, -145.0),
        pad_vis,
        box(28.5, -8, -151, 29.5, 16.5, -172, "wall"),
        plat(16.0, 30.0, -170.0, -210.0, 8.0),
        guide_strip(23.0, 8.0, -172.0, -200.0),
        box(16.0, 8.0, -184.0, 30.0, 9.0, -185.0, "ledge"),
        box(20.6, 8.0, -202.0, 25.4, 8.3, -206.5, "goal"),
        *build_cityscape(14, -225, floor_y=-125.0, seed=505, x_min=-40.0, x_max=38.0),
    ]
    anchors = [
        (-12.0, 11.2, -116.0),
        (11.0, 12.2, -116.0),
    ]
    enemies = [
        EnemySpec((-3.5, 1.0, -58.0), "goon", yaw=math.pi / 2, jacket=JACKET_CRIMSON),
        EnemySpec((-26.0, -6.5, -70.0), "goon", jacket=JACKET_AMBER),
        EnemySpec((-28.0, -6.5, -88.0), "shield", jacket=JACKET_TEAL),
        EnemySpec((-24.0, -6.5, -88.0), "gangster", jacket=JACKET_CRIMSON),
        EnemySpec((0.0, 3.0, -116.0), "gangster", yaw=-math.pi / 2, jacket=JACKET_TEAL),
        EnemySpec((24.0, 4.0, -135.0), "gangster", jacket=JACKET_CRIMSON),
        EnemySpec((19.5, 8.0, -192.0), "gangster", jacket=JACKET_CRIMSON),
        EnemySpec((23.0, 8.0, -196.0), "shield", jacket=JACKET_TEAL),
        EnemySpec((26.5, 8.0, -192.0), "gangster", jacket=JACKET_AMBER),
    ]
    lasers = [
        Laser((-32.0, -5.0, -82.0), (-20.0, -5.0, -82.0), move_axis=(0.0, 0.65, 0.0), move_speed=3.0),
        Laser((19.0, 5.4, -130.0), (29.0, 5.4, -130.0), move_axis=(0.0, 0.60, 0.0), move_speed=3.2),
        Laser((16.0, 9.4, -189.0), (30.0, 9.4, -189.0), move_axis=(0.0, 0.65, 0.0), move_speed=2.9),
    ]
    cps = [
        _cp(-7.5, 3.5, -63.0, -53.0, 1.0, spawn_x=-2.0, spawn_z=-58.0, spawn_yaw=-math.pi / 2),
        _cp(-31.0, -21.0, -101.0, -95.0, -6.5, spawn_x=-26.0, spawn_z=-98.0, spawn_yaw=0.0),
        _cp(-31.0, -21.0, -121.0, -111.0, 2.5, spawn_x=-26.0, spawn_z=-116.0, spawn_yaw=math.pi / 2),
        _cp(19.0, 29.0, -122.0, -111.0, 4.0, spawn_x=24.0, spawn_z=-116.0, spawn_yaw=0.0),
        _cp(17.0, 29.0, -179.0, -171.0, 8.0, spawn_x=23.0, spawn_z=-175.0, spawn_yaw=0.0),
    ]
    return Level("5  The Architect", "Sky-high Dharma Tower full-speed gauntlet", (0, 0.01, -2), 0.0, b,
                 anchors, cps, enemies=enemies, lasers=lasers, jump_pads=[shaft_pad, pad_trig], ramps=ramps,
                 kill_y=-24, sky=THEME_ARCHITECT.sky_horizon, theme=THEME_ARCHITECT)


LEVELS = [level_1, level_2, level_3, level_4, level_5]
