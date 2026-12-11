"""Player physics, Ghostrunner parkour movement, cyber-katana combat,
Sensory Boost slow-motion, Tempest shockwave, cybernetic gangsters/goons,
plasma projectiles, security lasers, and jump pads.
"""
from dataclasses import dataclass
import math
import numpy as np

# --- Tunables (metres, seconds) -------------------------------------------
GRAVITY = 22.0
RUN_SPEED = 9.8
CROUCH_SPEED = 4.2
GROUND_ACCEL = 10.0
AIR_ACCEL = 2.4
AIR_WISH_SPEED = 3.2
GROUND_FRICTION = 10.0
OVERSPEED_DECAY = 2.2
SLIDE_FRICTION = 2.0
SLIDE_MIN_START = 5.2
SLIDE_STEER = 2.0
JUMP_SPEED = 7.8
COYOTE_TIME = 0.12
BUFFER_TIME = 0.15
ROLL_WINDOW = 0.45
HARD_LANDING_VY = -20.0
DASH_IMPULSE = 10.5
DASH_TIME = 0.18
DASH_CHARGES = 2
DASH_RECHARGE = 1.45
SENSORY_TIME_SCALE = 0.24
SENSORY_STRAFE_SPEED = 13.5
SENSORY_DRAIN = 0.62
WALLRUN_MIN_SPEED = 2.5
WALLRUN_TIME = 1.55
WALLRUN_GRAVITY = 2.6
WALLJUMP_OUT = 8.4
WALLJUMP_UP = 10.6
GRAPPLE_RANGE = 32.0
GRAPPLE_CONE = math.cos(math.radians(28))
GRAPPLE_PULL = 28.0
GRAPPLE_REEL = 11.0
GRAPPLE_MIN_LEN = 1.5
GRAPPLE_ARRIVE = 2.8
GRAPPLE_LAUNCH_MIN, GRAPPLE_LAUNCH_MAX, GRAPPLE_LAUNCH_UP = 11.0, 14.5, 3.8
SLASH_RANGE = 4.3
SLASH_LUNGE_RANGE = 6.0
SLASH_CONE = math.cos(math.radians(48))
DEFLECT_RANGE = 4.6
DEFLECT_CONE = math.cos(math.radians(56))
TEMPEST_RANGE = 17.0
TEMPEST_CONE = math.cos(math.radians(46))
SHURIKEN_MAX = 3
SHURIKEN_RECHARGE = 3.0
SHURIKEN_SPEED = 44.0
ENEMY_DETECT_RANGE = 38.0
ENEMY_AIM_TIME = 0.72
ENEMY_COOLDOWN = 1.35
BOLT_SPEED = 24.0
DEFLECT_BOLT_SPEED = 46.0
HALF_W = 0.3
STAND_H, CROUCH_H = 1.8, 1.0
STAND_EYE, CROUCH_EYE = 1.62, 0.85
STEP_HEIGHT = 0.4
VAULT_MAX = 1.3
CLIMB_MAX = 2.4
EPS = 1e-4

SOLID_KINDS = {"solid", "ledge", "wall", "lava", "goal", "deco", "accent", "building"}


@dataclass
class Box:
    min: tuple
    max: tuple
    kind: str = "solid"     # solid | ledge | wall | lava | goal | deco | accent | building | guide | checkpoint | boost

    @property
    def solid(self):
        return self.kind in SOLID_KINDS



@dataclass
class Ramp:
    """Smooth slanted 3D ramp for satisfying downhill slides (no stairs!)."""
    x0: float
    x1: float
    z0: float
    z1: float
    y0: float
    y1: float
    axis: str = "z"  # "z": y interpolates from y0@z0 to y1@z1; "x": y0@x0 to y1@x1

    def contains_xz(self, x: float, z: float, pad: float = 0.22) -> bool:
        xmin, xmax = min(self.x0, self.x1) - pad, max(self.x0, self.x1) + pad
        zmin, zmax = min(self.z0, self.z1) - pad, max(self.z0, self.z1) + pad
        return xmin <= x <= xmax and zmin <= z <= zmax

    def height_at(self, x: float, z: float) -> float:
        if self.axis == "z":
            span = self.z1 - self.z0
            t = (z - self.z0) / span if abs(span) > 1e-5 else 0.0
        else:
            span = self.x1 - self.x0
            t = (x - self.x0) / span if abs(span) > 1e-5 else 0.0
        t = max(0.0, min(1.0, t))
        return self.y0 + (self.y1 - self.y0) * t

    def downhill_dir(self):
        if self.axis == "z":
            s = 1.0 if self.z1 > self.z0 else -1.0
            return np.array([0.0, 0.0, s if self.y1 < self.y0 else -s], dtype=float)
        s = 1.0 if self.x1 > self.x0 else -1.0
        return np.array([s if self.y1 < self.y0 else -s, 0.0, 0.0], dtype=float)

    def slope_grade(self) -> float:
        span = abs(self.z1 - self.z0) if self.axis == "z" else abs(self.x1 - self.x0)
        return abs(self.y1 - self.y0) / max(span, 0.5)


@dataclass
class EnemySpec:
    pos: tuple              # feet pos of the cybernetic gangster/goon
    kind: str = "goon"      # "goon" (street punk) | "gangster" (armored cyber-gangster)
    yaw: float = 0.0
    jacket: tuple = (0.78, 0.14, 0.36)  # neon street jacket color


@dataclass
class Enemy:
    spawn_pos: tuple
    kind: str
    pos: np.ndarray
    jacket: tuple = (0.78, 0.14, 0.36)
    facing: float = 0.0
    alive: bool = True
    spotted: bool = False
    aim_timer: float = 0.0
    cooldown: float = 0.4
    death_timer: float = 0.0
    strafe_dir: float = 1.0
    strafe_timer: float = 1.2
    walk_phase: float = 0.0
    moving: bool = False
    taunt_timer: float = 2.2
    bounds: tuple = None

    def center(self):
        return self.pos + np.array([0.0, 1.15, 0.0])

    def eye(self):
        return self.pos + np.array([0.0, 1.52, 0.0])

    def radius(self):
        return 0.98


@dataclass
class Projectile:
    pos: np.ndarray
    vel: np.ndarray
    friendly: bool = False
    life: float = 4.0
    owner_idx: int = -1
    kind: str = 'bolt'  # 'bolt' | 'shuriken'


@dataclass
class Laser:
    a: tuple
    b: tuple
    move_axis: tuple = (0.0, 0.0, 0.0)
    move_speed: float = 0.0
    phase: float = 0.0

    def endpoints(self, t: float):
        if self.move_speed == 0.0:
            return np.array(self.a, dtype=float), np.array(self.b, dtype=float)
        off = np.array(self.move_axis, dtype=float) * math.sin(t * self.move_speed + self.phase)
        return np.array(self.a, dtype=float) + off, np.array(self.b, dtype=float) + off


@dataclass
class JumpPad:
    box: Box
    boost_vy: float = 15.5
    boost_fwd: float = 2.0


@dataclass
class Particle:
    pos: np.ndarray
    vel: np.ndarray
    color: tuple
    size: float
    life: float
    max_life: float


def aabb_overlap(amin, amax, bmin, bmax):
    return (amin[0] < bmax[0] - EPS and amax[0] > bmin[0] + EPS and
            amin[1] < bmax[1] - EPS and amax[1] > bmin[1] + EPS and
            amin[2] < bmax[2] - EPS and amax[2] > bmin[2] + EPS)


def ray_box(origin, direction, box):
    tmin, tmax = 0.0, math.inf
    for a in range(3):
        d = direction[a]
        if abs(d) < 1e-9:
            if origin[a] < box.min[a] or origin[a] > box.max[a]:
                return None
            continue
        t1 = (box.min[a] - origin[a]) / d
        t2 = (box.max[a] - origin[a]) / d
        if t1 > t2:
            t1, t2 = t2, t1
        tmin, tmax = max(tmin, t1), min(tmax, t2)
        if tmin > tmax:
            return None
    return tmin


def segment_point_dist(a, b, p):
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-8:
        return float(np.linalg.norm(p - a))
    t = max(0.0, min(1.0, float(np.dot(p - a, ab)) / denom))
    proj = a + ab * t
    return float(np.linalg.norm(p - proj))


def look_vectors(yaw, pitch):
    cp = math.cos(pitch)
    forward = np.array([math.sin(yaw) * cp, math.sin(pitch), -math.cos(yaw) * cp])
    flat_fwd = np.array([math.sin(yaw), 0.0, -math.cos(yaw)])
    right = np.array([math.cos(yaw), 0.0, math.sin(yaw)])
    return forward, flat_fwd, right


class Player:
    def __init__(self, world, spawn, yaw=0.0):
        self.world = world
        self.reset(spawn, yaw)

    def reset(self, spawn, yaw=0.0, cleared_enemies=()):
        self.pos = np.array(spawn, dtype=float)
        self.vel = np.zeros(3)
        self.yaw, self.pitch = yaw, 0.0
        self.height = STAND_H
        self.eye_h = STAND_EYE
        self.state = "normal"
        self.on_ground = False
        self.coyote = 0.0
        self.jump_buf = self.dash_buf = self.grapple_buf = 0.0
        self.crouch_buf = self.slash_buf = 0.0
        self.dash_charges = float(DASH_CHARGES)
        self.dash_timer = 0.0
        self.slowmo_active = False
        self._was_slowmo = False
        self.focus = 100.0
        self.shuriken_charges = float(SHURIKEN_MAX)
        self.shuriken_throw_timer = 0.0
        self.shuriken_buf = 0.0
        self.on_ramp = False
        self.tempest_timer = 0.0
        self.slash_timer = 0.0
        self.slash_cooldown = 0.0
        self.slash_side = 1
        self.slash_hit_flash = 0.0
        self.hitstop = 0.0
        self.wall_normal = None
        self.wall_dir = None
        self.wall_timer = 0.0
        self.wall_coyote = 0.0
        self.last_wall_normal = None
        self.wall_cooldown = 0.0
        self.grapple_anchor = None
        self.grapple_fire_timer = 0.0
        self.rope_len = 0.0
        self.climb = None
        self.land_dip = 0.0
        self.roll_timer = 0.0
        self.cam_roll = 0.0
        self.boost_cd = 0.0
        self.events = set()
        self.dead = False
        self.finished = False
        self._hits = []
        self.enemies = []
        self.projectiles = []
        self.particles = []
        self.reset_combat_entities(cleared_enemies)

    def _find_support_bounds(self, pos):
        px, py, pz = pos
        best = None
        for b in self.world.boxes:
            if not b.solid or b.kind == "building":
                continue
            if (b.min[0] <= px <= b.max[0] and b.min[2] <= pz <= b.max[2]
                    and abs(b.max[1] - py) < 0.85):
                area = (b.max[0] - b.min[0]) * (b.max[2] - b.min[2])
                if best is None or area > best[0]:
                    margin = 0.75
                    best = (area, (b.min[0] + margin, b.max[0] - margin,
                                   b.min[2] + margin, b.max[2] - margin))
        return best[1] if best else (px - 1.5, px + 1.5, pz - 1.5, pz + 1.5)

    def reset_combat_entities(self, cleared_enemies=()):
        cleared = set(cleared_enemies)
        self.enemies = [
            Enemy(
                spawn_pos=e.pos,
                kind=e.kind,
                pos=np.array(e.pos, dtype=float),
                jacket=e.jacket,
                facing=e.yaw,
                alive=(i not in cleared),
                spotted=False,
                aim_timer=0.0,
                cooldown=0.35 + (i % 3) * 0.15,
                strafe_dir=1.0 if (i % 2 == 0) else -1.0,
                strafe_timer=1.0 + (i % 4) * 0.45,
                taunt_timer=1.4 + (i % 3) * 0.9,
                bounds=self._find_support_bounds(e.pos),
            )
            for i, e in enumerate(getattr(self.world, "enemies", []))
        ]
        self.projectiles = []
        self.particles = []

    @property
    def eye(self):
        return self.pos + np.array([0.0, self.eye_h - self.land_dip, 0.0])

    @property
    def speed_h(self):
        return math.hypot(self.vel[0], self.vel[2])

    @property
    def time_scale(self):
        return SENSORY_TIME_SCALE if self.slowmo_active else 1.0

    def aabb(self, pos=None, height=None):
        p = self.pos if pos is None else pos
        h = self.height if height is None else height
        return ((p[0] - HALF_W, p[1], p[2] - HALF_W), (p[0] + HALF_W, p[1] + h, p[2] + HALF_W))

    def space_free(self, pos, height):
        mn, mx = self.aabb(pos, height)
        return not any(b.solid and aabb_overlap(mn, mx, b.min, b.max) for b in self.world.boxes)

    def has_los(self, a, b):
        to = b - a
        dist = float(np.linalg.norm(to))
        if dist < 1e-4:
            return True
        d = to / dist
        return not any(
            box.solid and (t := ray_box(a, d, box)) is not None and t < dist - 0.35
            for box in self.world.boxes
        )

    def wish_dir(self, inp):
        _, fwd, right = look_vectors(self.yaw, 0.0)
        w = fwd * inp.move_y + right * inp.move_x
        n = np.linalg.norm(w)
        return (w / n if n > 1e-6 else np.zeros(3)), min(1.0, n)

    def touching_wall(self, kinds=("wall",)):
        mn, mx = self.aabb()
        grow = 0.22
        pmn = (mn[0] - grow, mn[1] + 0.2, mn[2] - grow)
        pmx = (mx[0] + grow, mx[1] - 0.2, mx[2] + grow)
        best = None
        for b in self.world.boxes:
            if b.kind not in kinds or not aabb_overlap(pmn, pmx, b.min, b.max):
                continue
            gaps = [(mn[0] - b.max[0], (1, 0, 0)), (b.min[0] - mx[0], (-1, 0, 0)),
                    (mn[2] - b.max[2], (0, 0, 1)), (b.min[2] - mx[2], (0, 0, -1))]
            gap, n = max(gaps, key=lambda g: g[0])
            if gap > -0.05 and (best is None or gap > best[0]):
                best = (gap, np.array(n, dtype=float), b)
        return (best[1], best[2]) if best else (None, None)

    def enemy_in_slash_range(self):
        fwd, _, _ = look_vectors(self.yaw, self.pitch)
        eye = self.eye
        best, best_d = None, SLASH_LUNGE_RANGE
        for e in self.enemies:
            if not e.alive:
                continue
            to = e.center() - eye
            dist = float(np.linalg.norm(to))
            if dist < best_d and float(np.dot(to / max(dist, 1e-5), fwd)) > SLASH_CONE:
                if self.has_los(eye, e.center()):
                    best, best_d = e, dist
        return best

    def _spawn_sparks(self, pos, count, color, speed=9.5, size=0.09, life=0.38):
        for i in range(count):
            ang1 = (i * 2.39996) + (pos[0] + pos[2])
            ang2 = ((i * 0.73) % 1.0 - 0.35) * math.pi
            d = np.array([math.cos(ang1) * math.cos(ang2),
                          math.sin(ang2) + 0.35,
                          math.sin(ang1) * math.cos(ang2)], dtype=float)
            d /= max(1e-4, float(np.linalg.norm(d)))
            spd = speed * (0.45 + 0.75 * ((i * 37 % 100) / 100.0))
            self.particles.append(Particle(
                pos=np.array(pos, dtype=float),
                vel=d * spd,
                color=color,
                size=size * (0.7 + 0.6 * ((i * 19 % 100) / 100.0)),
                life=life,
                max_life=life,
            ))

    # -- main update --------------------------------------------------------
    def update(self, inp, dt, world_time=0.0, first_substep=True, real_dt=None):
        if real_dt is None:
            real_dt = dt
        if first_substep:
            self.events = set()
            self._consume_presses(inp)
        self._tick_timers(dt, real_dt)
        self._update_particles(dt)
        self._update_sensory_boost(inp, real_dt)

        if self.state == "climb":
            self._update_climb(dt)
            self._update_combat_world(dt, world_time)
            return

        wish, wish_amt = self.wish_dir(inp)
        self._update_crouch(inp)
        was_ground = self.on_ground

        self._try_slash()
        self._try_shuriken()
        self._try_tempest(inp)
        self._try_dash(wish, inp)

        if self.state == "grapple":
            self._update_grapple(inp, wish, dt)
        else:
            self._try_grapple()
            if self.state == "grapple":
                self._update_grapple(inp, wish, dt)
            elif self.state == "wallrun":
                self._update_wallrun(inp, dt)
            else:
                self._update_move(inp, wish, wish_amt, dt)
        self._try_jump(inp)

        pre_vel = self.vel.copy()
        self._move_and_collide(dt)
        if self.state == "grapple":
            self._apply_rope()
        self._post_move(inp, wish, wish_amt, pre_vel, was_ground)
        self._update_jump_pads()
        self._update_combat_world(dt, world_time)

    def _consume_presses(self, inp):
        if inp.jump_pressed:
            self.jump_buf = BUFFER_TIME
        if inp.dash_pressed:
            self.dash_buf = BUFFER_TIME
        if inp.grapple_pressed:
            self.grapple_buf = BUFFER_TIME
        if inp.crouch_pressed:
            self.crouch_buf = ROLL_WINDOW
        if getattr(inp, "slash_pressed", False):
            self.slash_buf = 0.12
        if getattr(inp, "shuriken_pressed", False):
            self.shuriken_buf = 0.14

    def _tick_timers(self, dt, real_dt):
        for name in ("jump_buf", "dash_buf", "grapple_buf", "crouch_buf", "slash_buf",
                     "coyote", "wall_coyote", "wall_cooldown", "dash_timer", "roll_timer",
                     "grapple_fire_timer", "slash_timer", "slash_cooldown",
                     "slash_hit_flash", "tempest_timer", "boost_cd",
                     "shuriken_buf", "shuriken_throw_timer"):
            setattr(self, name, max(0.0, getattr(self, name) - real_dt))
        if not self.slowmo_active and self.dash_charges < DASH_CHARGES:
            self.dash_charges = min(DASH_CHARGES, self.dash_charges + dt / DASH_RECHARGE)
        self.focus = min(100.0, self.focus + dt * 3.8)
        if self.shuriken_charges < SHURIKEN_MAX:
            self.shuriken_charges = min(float(SHURIKEN_MAX), self.shuriken_charges + dt / SHURIKEN_RECHARGE)
        self.land_dip = max(0.0, self.land_dip - dt * 1.6) if self.roll_timer <= 0 else self.land_dip

    def _update_sensory_boost(self, inp, real_dt):
        dash_held = getattr(inp, "dash_held", False)
        can_slow = (not self.on_ground and self.state not in ("climb", "grapple", "wallrun")
                    and self.dash_timer <= 0 and self.dash_charges > 0.08)
        if dash_held and can_slow:
            if not self.slowmo_active:
                self.slowmo_active = True
                self.events.add("slowmo_start")
            self.dash_charges = max(0.0, self.dash_charges - SENSORY_DRAIN * real_dt)
            if self.dash_charges <= 0.05:
                self.slowmo_active = False
        else:
            if self.slowmo_active:
                self.slowmo_active = False
                if not self.on_ground and self.dash_charges >= 0.35:
                    self.dash_buf = BUFFER_TIME
        self._was_slowmo = self.slowmo_active

    def _try_slash(self):
        if self.slash_buf <= 0 or self.slash_cooldown > 0 or self.state == "climb":
            return
        self.slash_buf = 0.0
        self.slash_timer = 0.24
        self.slash_cooldown = 0.21
        self.slash_side = -self.slash_side
        self.events.add("slash")

        fwd, flat_fwd, _ = look_vectors(self.yaw, self.pitch)
        eye = self.eye
        hit_any = False

        for proj in self.projectiles:
            if proj.friendly:
                continue
            to = proj.pos - eye
            dist = float(np.linalg.norm(to))
            if dist <= DEFLECT_RANGE and float(np.dot(to / max(dist, 1e-5), fwd)) > DEFLECT_CONE:
                proj.friendly = True
                proj.vel = fwd * DEFLECT_BOLT_SPEED
                proj.life = 3.0
                self.dash_charges = min(DASH_CHARGES, self.dash_charges + 0.55)
                self.focus = min(100.0, self.focus + 28.0)
                self.slash_hit_flash = 0.18
                self.hitstop = max(self.hitstop, 0.050)
                self._spawn_sparks(proj.pos, 16, (1.0, 0.92, 0.35), speed=12.0, size=0.08)
                self.events.add("deflect")
                hit_any = True

        lunge_target = None
        lunge_dist = SLASH_LUNGE_RANGE
        for e in self.enemies:
            if not e.alive:
                continue
            c = e.center()
            to = c - eye
            dist = float(np.linalg.norm(to))
            if dist > SLASH_LUNGE_RANGE:
                continue
            d = to / max(dist, 1e-5)
            if float(np.dot(d, fwd)) < SLASH_CONE or not self.has_los(eye, c):
                continue
            if dist <= SLASH_RANGE + e.radius() * 0.55:
                if self._is_front_shielded(e, eye):
                    self._spawn_sparks(e.center() - d * 0.65, 16, (0.15, 0.90, 1.00), speed=10.5, size=0.09, life=0.30)
                    self.vel[0] -= d[0] * 6.5
                    self.vel[2] -= d[2] * 6.5
                    self.hitstop = max(self.hitstop, 0.035)
                    self.events.add("shield_block")
                    hit_any = True
                else:
                    self._kill_enemy(e)
                    hit_any = True
            elif dist < lunge_dist:
                lunge_target, lunge_dist = e, dist

        if lunge_target is not None and not hit_any:
            to = lunge_target.center() - eye
            d = to / max(1e-5, float(np.linalg.norm(to)))
            if self._is_front_shielded(lunge_target, eye):
                self._spawn_sparks(lunge_target.center() - d * 0.65, 16, (0.15, 0.90, 1.00), speed=10.5, size=0.09, life=0.30)
                self.vel[0] -= d[0] * 6.0
                self.vel[2] -= d[2] * 6.0
                self.hitstop = max(self.hitstop, 0.035)
                self.events.add("shield_block")
                hit_any = True
            else:
                self.vel = d * max(16.0, self.speed_h + 6.0)
                self.vel[1] = max(self.vel[1], 2.5)
                self._kill_enemy(lunge_target)
                hit_any = True

        if not hit_any:
            self.vel[0] += flat_fwd[0] * 1.4
            self.vel[2] += flat_fwd[2] * 1.4

    def _is_front_shielded(self, enemy, attack_pos) -> bool:
        if enemy.kind != "shield":
            return False
        dx = float(attack_pos[0] - enemy.pos[0])
        dz = float(attack_pos[2] - enemy.pos[2])
        d_len = math.hypot(dx, dz)
        if d_len < 1e-4:
            return False
        fx, fz = math.sin(enemy.facing), math.cos(enemy.facing)
        return (dx * fx + dz * fz) / d_len > 0.32

    def _kill_enemy(self, enemy):
        if not enemy.alive:
            return
        enemy.alive = False
        enemy.death_timer = 0.4
        c = enemy.center()
        self._spawn_sparks(c, 20, (1.0, 0.22, 0.28), speed=11.0, size=0.11, life=0.45)
        self._spawn_sparks(c, 10, (0.12, 0.96, 1.00), speed=13.5, size=0.08, life=0.32)
        self.dash_charges = min(DASH_CHARGES, self.dash_charges + 0.75)
        self.focus = min(100.0, self.focus + 35.0)
        self.shuriken_charges = min(float(SHURIKEN_MAX), self.shuriken_charges + 1.0)
        self.slash_hit_flash = 0.20
        self.hitstop = max(self.hitstop, 0.045)
        self.events.add("kill")


    def _try_shuriken(self):
        if self.shuriken_buf <= 0 or self.shuriken_charges < 1.0 or self.state == "climb":
            return
        self.shuriken_buf = 0.0
        self.shuriken_charges -= 1.0
        self.shuriken_throw_timer = 0.24
        fwd, _, right = look_vectors(self.yaw, self.pitch)
        eye = self.eye
        # Gentle magnetic aim-assist toward visible gangsters near crosshair
        best_dir = fwd
        best_dot = math.cos(math.radians(10.0))
        for e in self.enemies:
            if not e.alive:
                continue
            to = e.center() - eye
            dist = float(np.linalg.norm(to))
            if 1.0 < dist < 48.0:
                d = to / dist
                dot = float(np.dot(d, fwd))
                if dot > best_dot and self.has_los(eye, e.center()):
                    best_dot = dot
                    best_dir = d
        spawn_p = eye + best_dir * 0.65 - right * 0.16 - np.array([0.0, 0.06, 0.0])
        self.projectiles.append(Projectile(
            pos=spawn_p,
            vel=best_dir * SHURIKEN_SPEED,
            friendly=True,
            life=2.2,
            owner_idx=-1,
            kind="shuriken",
        ))
        self.events.add("shuriken")

    def _try_tempest(self, inp):
        if not getattr(inp, "ability_pressed", False) or self.focus < 100.0:
            return
        self.focus = 0.0
        self.tempest_timer = 0.38
        self.hitstop = max(self.hitstop, 0.055)
        self.events.add("tempest")

        fwd, _, _ = look_vectors(self.yaw, self.pitch)
        eye = self.eye
        self._spawn_sparks(eye + fwd * 1.8, 24, (0.12, 0.96, 1.00), speed=18.0, size=0.12, life=0.38)

        for e in self.enemies:
            if not e.alive:
                continue
            c = e.center()
            to = c - eye
            dist = float(np.linalg.norm(to))
            if dist <= TEMPEST_RANGE and float(np.dot(to / max(dist, 1e-5), fwd)) > TEMPEST_CONE:
                if self.has_los(eye, c):
                    self._kill_enemy(e)

        for proj in self.projectiles:
            if proj.friendly:
                continue
            to = proj.pos - eye
            dist = float(np.linalg.norm(to))
            if dist <= TEMPEST_RANGE and float(np.dot(to / max(dist, 1e-5), fwd)) > TEMPEST_CONE:
                proj.friendly = True
                proj.vel = fwd * DEFLECT_BOLT_SPEED
                proj.life = 3.0
                self.events.add("deflect")

    def _update_crouch(self, inp):
        want_low = inp.crouch_held or self.state == "slide"
        if want_low and self.height != CROUCH_H and self.state not in ("wallrun", "grapple"):
            self.height = CROUCH_H
        elif not want_low and self.height != STAND_H:
            if self.space_free(self.pos, STAND_H):
                self.height = STAND_H
        target_eye = CROUCH_EYE if self.height == CROUCH_H else STAND_EYE
        self.eye_h += (target_eye - self.eye_h) * 0.25

        if (self.state == "normal" and self.on_ground and self.crouch_buf > 0
                and inp.crouch_held and self.speed_h >= SLIDE_MIN_START):
            self.state = "slide"
            self.crouch_buf = 0.0
            self.height = CROUCH_H
            boost = 2.0 if self.speed_h < RUN_SPEED + 4 else 0.5
            self.vel[[0, 2]] *= (self.speed_h + boost) / self.speed_h
            self.focus = min(100.0, self.focus + 5.0)
            self.events.add("slide")

    def _accelerate(self, wish, wish_speed, accel, dt):
        cur = self.vel[0] * wish[0] + self.vel[2] * wish[2]
        add = wish_speed - cur
        if add <= 0:
            return
        amt = min(accel * dt * wish_speed, add)
        self.vel[0] += wish[0] * amt
        self.vel[2] += wish[2] * amt

    def _update_move(self, inp, wish, wish_amt, dt):
        dashing = self.dash_timer > 0
        if not dashing:
            self.vel[1] -= GRAVITY * dt
        sp = self.speed_h
        if self.state == "slide":
            if sp > 0:
                new = max(0.0, sp - SLIDE_FRICTION * dt)
                self.vel[[0, 2]] *= new / sp
                if wish_amt > 0:
                    cur = math.atan2(self.vel[2], self.vel[0])
                    tgt = math.atan2(wish[2], wish[0])
                    d = (tgt - cur + math.pi) % (2 * math.pi) - math.pi
                    if abs(d) < math.radians(120):
                        cur += max(-SLIDE_STEER * dt, min(SLIDE_STEER * dt, d))
                        self.vel[0], self.vel[2] = math.cos(cur) * new, math.sin(cur) * new
            if self.speed_h < 2.5 or (not inp.crouch_held and self.speed_h < RUN_SPEED * 0.8) \
                    or not self.on_ground:
                self.state = "normal"
            return
        if self.on_ground and not dashing:
            max_speed = CROUCH_SPEED if self.height == CROUCH_H else RUN_SPEED
            if wish_amt > 0:
                if sp > max_speed:
                    new = max(max_speed, sp - OVERSPEED_DECAY * dt)
                    self.vel[[0, 2]] *= new / sp
                    self.vel[[0, 2]] = _rotate_towards(self.vel[[0, 2]], wish[[0, 2]], 3.2 * dt)
                else:
                    self._accelerate(wish, max_speed * wish_amt, GROUND_ACCEL, dt)
            else:
                drop = max(sp, 2.0) * GROUND_FRICTION * dt
                if sp > 0:
                    self.vel[[0, 2]] *= max(0.0, sp - drop) / sp
        elif not self.on_ground:
            if self.slowmo_active and wish_amt > 0:
                self._accelerate(wish, SENSORY_STRAFE_SPEED * wish_amt, 28.0, dt)
            else:
                self._accelerate(wish, AIR_WISH_SPEED * wish_amt, AIR_ACCEL * 10, dt)

    def _try_jump(self, inp):
        if self.jump_buf <= 0 or self.state == "climb":
            return
        if self.state == "grapple":
            self.state = "normal"
            self.grapple_anchor = None
            self.vel[1] = max(self.vel[1], 0) + 5.2
            self.jump_buf = 0
            self.events.add("jump")
            return
        n = self.wall_normal if self.state == "wallrun" else None
        if n is None and self.wall_coyote > 0:
            n = self.last_wall_normal
        if n is None and not self.on_ground and self.coyote <= 0:
            n, _ = self.touching_wall()
        if n is not None and not self.on_ground:
            along = self.vel - n * np.dot(self.vel, n)
            along[1] = 0
            self.vel = along * 1.06 + n * WALLJUMP_OUT
            self.vel[1] = WALLJUMP_UP
            self.last_wall_normal = n
            self.wall_cooldown = 0.24
            self.state = "normal"
            self.wall_normal = None
            self.jump_buf = 0
            self.focus = min(100.0, self.focus + 6.0)
            self.events.update({"jump", "walljump"})
            return
        if self.on_ground or self.coyote > 0:
            self.vel[1] = JUMP_SPEED
            if self.state == "slide":
                self.vel[0] *= 1.12
                self.vel[2] *= 1.12
                self.state = "normal"
                self.events.add("slidejump")
            self.on_ground = False
            self.coyote = 0
            self.jump_buf = 0
            self.events.add("jump")

    def _try_dash(self, wish, inp):
        if self.dash_buf <= 0 or self.state in ("climb",):
            return
        if self.slowmo_active and getattr(inp, "dash_held", False):
            return
        cost = 0.35 if self._was_slowmo else 1.0
        if self.dash_charges < cost:
            return
        _, fwd, _ = look_vectors(self.yaw, 0)
        d = wish if np.linalg.norm(wish) > 0 else fwd
        self.vel[0] += d[0] * DASH_IMPULSE
        self.vel[2] += d[2] * DASH_IMPULSE
        if not self.on_ground:
            self.vel[1] = max(self.vel[1], 1.2)
        self.dash_charges = max(0.0, self.dash_charges - cost)
        self.dash_timer = DASH_TIME
        self.dash_buf = 0
        self.slowmo_active = False
        if self.state == "wallrun":
            self.state = "normal"
        self.events.add("dash")

    def _start_wallrun(self, n):
        d = self.vel.copy()
        d[1] = 0
        d -= n * np.dot(d, n)
        sp = float(np.linalg.norm(d))
        self.state = "wallrun"
        self.wall_normal = n
        self.wall_timer = WALLRUN_TIME
        if sp > 2.2:
            # Classic horizontal Ghostrunner wallrun along the billboard
            self.wall_dir = d / sp
            self.vel[1] = min(4.2, max(self.vel[1], 1.8))
            spd = max(sp, self.speed_h * 0.92, 9.0)
            self.vel[0], self.vel[2] = self.wall_dir[0] * spd, self.wall_dir[2] * spd
        else:
            # Smooth vertical wall-cling inside a walljump elevator shaft!
            self.wall_dir = np.zeros(3)
            self.vel[0] *= 0.25
            self.vel[2] *= 0.25
            self.vel[1] = min(5.5, max(self.vel[1], 1.6))
        self.focus = min(100.0, self.focus + 5.0)
        self.events.add("wallrun")

    def _update_wallrun(self, inp, dt):
        self.wall_timer -= dt
        n, _ = self.touching_wall()
        if n is None or self.wall_timer <= 0 or self.on_ground or inp.move_y < -0.5 \
                or np.dot(n, self.wall_normal) < 0.9:
            self._end_wallrun()
            self.vel[1] -= GRAVITY * dt
            return
        self.vel[1] -= WALLRUN_GRAVITY * dt
        if float(np.linalg.norm(self.wall_dir)) > 0.5:
            sp = max(self.speed_h, 7.2)
            self.vel[0], self.vel[2] = self.wall_dir[0] * sp, self.wall_dir[2] * sp
        else:
            # Gentle wall-cling friction while ready to walljump to opposite wall
            self.vel[1] = max(self.vel[1], -2.2)

    def _end_wallrun(self):
        if self.state == "wallrun":
            self.state = "normal"
            self.last_wall_normal = self.wall_normal
            self.wall_coyote = 0.18
            self.wall_cooldown = 0.35
            self.wall_normal = None

    def grapple_target(self):
        fwd, _, _ = look_vectors(self.yaw, self.pitch)
        eye = self.eye
        best, best_score = None, -1.0
        for a in self.world.anchors:
            to = np.array(a) - eye
            dist = np.linalg.norm(to)
            if dist > GRAPPLE_RANGE or dist < 2.0:
                continue
            d = to / dist
            score = float(np.dot(d, fwd))
            if score < GRAPPLE_CONE or score <= best_score:
                continue
            if any(b.solid and (t := ray_box(eye, d, b)) is not None and t < dist - 0.6
                   for b in self.world.boxes):
                continue
            best, best_score = a, score
        return best

    def _try_grapple(self):
        if self.grapple_buf <= 0 or self.state in ("climb",):
            return
        target = self.grapple_target()
        if target is None:
            return
        self.grapple_buf = 0
        self.slowmo_active = False
        self._end_wallrun()
        self.state = "grapple"
        self.grapple_anchor = np.array(target, dtype=float)
        self.grapple_fire_timer = 0.25
        self.rope_len = float(np.linalg.norm(self.grapple_anchor - self._rope_point()))
        if self.on_ground:
            self.vel[1] = max(self.vel[1], 4.2)
        self.focus = min(100.0, self.focus + 6.0)
        self.events.add("grapple")

    def _rope_point(self):
        return self.pos + np.array([0.0, 1.3, 0.0])

    def _update_grapple(self, inp, wish, dt):
        if not inp.grapple_held:
            self.state = "normal"
            self.grapple_anchor = None
            self._update_move(inp, wish, float(np.linalg.norm(wish)), dt)
            return
        to = self.grapple_anchor - self._rope_point()
        dist = np.linalg.norm(to)
        if dist < GRAPPLE_ARRIVE:
            _, fwd, _ = look_vectors(self.yaw, 0.0)
            hs = max(GRAPPLE_LAUNCH_MIN, min(GRAPPLE_LAUNCH_MAX, self.speed_h))
            self.vel = fwd * hs
            self.vel[1] = GRAPPLE_LAUNCH_UP
            self.state = "normal"
            self.grapple_anchor = None
            self.events.add("grapple_launch")
            return
        self.vel[1] -= GRAVITY * dt
        self.vel += to / dist * GRAPPLE_PULL * dt
        self._accelerate(wish, AIR_WISH_SPEED, AIR_ACCEL * 10, dt)
        self.rope_len = max(GRAPPLE_MIN_LEN, min(self.rope_len, dist) - GRAPPLE_REEL * dt)

    def _apply_rope(self):
        if self.grapple_anchor is None:
            return
        to = self.grapple_anchor - self._rope_point()
        dist = np.linalg.norm(to)
        if dist > self.rope_len:
            d = to / dist
            target = self.pos + d * (dist - self.rope_len)
            if self.space_free(target, self.height):
                self.pos = target
            radial = np.dot(self.vel, d)
            if radial < 0:
                self.vel -= d * radial

    def _try_ledge(self, inp, wish, pre_vel):
        if self.state in ("grapple", "climb") or inp.move_y <= 0.3:
            return False
        for box, normal in self._hits:
            if box.kind == "lava" or np.dot(wish, -normal) < 0.5:
                continue
            top = box.max[1]
            h = top - self.pos[1]
            if h <= 0.05 or h > CLIMB_MAX:
                continue
            is_vault = h <= VAULT_MAX
            if not is_vault and not (inp.jump_held or self.jump_buf > 0 or not self.on_ground):
                continue
            if is_vault and self.on_ground and np.linalg.norm(pre_vel[[0, 2]]) < 2.0 and not inp.jump_held:
                continue
            into = -normal
            for height in (STAND_H, CROUCH_H):
                end = self.pos + into * (HALF_W * 2 + 0.25)
                end[1] = top + 0.01
                if self.space_free(end, height):
                    speed = float(np.linalg.norm(pre_vel[[0, 2]]))
                    self.state = "climb"
                    self.height = height
                    self.jump_buf = 0
                    self.climb = {"start": self.pos.copy(), "end": end, "t": 0.0,
                                  "dur": 0.19 if is_vault else 0.36,
                                  "dir": into,
                                  "speed": max(speed, 6.8) if is_vault else 4.5}
                    self.vel[:] = 0
                    self.events.add("vault" if is_vault else "climb")
                    return True
        return False

    def _update_climb(self, dt):
        c = self.climb
        c["t"] += dt / c["dur"]
        t = min(1.0, c["t"])
        up_t = min(1.0, t * 1.6)
        fw_t = max(0.0, (t - 0.35) / 0.65)
        s = lambda x: x * x * (3 - 2 * x)
        p = c["start"].copy()
        p[1] += (c["end"][1] - c["start"][1]) * s(up_t)
        p[0] += (c["end"][0] - c["start"][0]) * s(fw_t)
        p[2] += (c["end"][2] - c["start"][2]) * s(fw_t)
        self.pos = p
        if t >= 1.0:
            self.state = "normal"
            self.vel = c["dir"] * c["speed"]
            self.vel[1] = 0.0
            self.on_ground = True
            self.climb = None

    def _move_and_collide(self, dt):
        self._hits = []
        was_on_ramp = getattr(self, "on_ramp", False)
        self.on_ground = False
        self.on_ramp = False
        travel = np.linalg.norm(self.vel) * dt
        steps = max(1, int(math.ceil(travel / 0.2)))
        sdt = dt / steps
        for _ in range(steps):
            for axis in (1, 0, 2):
                self._move_axis(axis, self.vel[axis] * sdt)
            self._apply_ramps(sdt, was_on_ramp)

    def _apply_ramps(self, dt, was_on_ramp):
        ramps = getattr(self.world, "ramps", ())
        if not ramps:
            return
        px, py, pz = self.pos
        snap_tol = 0.72 if (was_on_ramp or self.state == "slide") else 0.40
        for r in ramps:
            if not r.contains_xz(px, pz):
                continue
            ys = r.height_at(px, pz)
            if ys - 0.85 <= py <= ys + snap_tol and self.vel[1] <= 3.0:
                self.pos[1] = ys + 0.002
                self.vel[1] = 0.0
                self.on_ground = True
                self.on_ramp = True
                # Smooth downhill slide acceleration!
                dh = r.downhill_dir()
                grade = r.slope_grade()
                if self.state == "slide":
                    accel = 18.0 * max(0.35, grade)
                    self.vel[0] += dh[0] * accel * dt
                    self.vel[2] += dh[2] * accel * dt
                    sp = self.speed_h
                    if sp > 23.0:
                        self.vel[0] *= 23.0 / sp
                        self.vel[2] *= 23.0 / sp
                else:
                    # Natural downhill momentum even while sprinting down the ramp
                    accel = 6.5 * max(0.25, grade)
                    self.vel[0] += dh[0] * accel * dt
                    self.vel[2] += dh[2] * accel * dt
                break

    def _move_axis(self, axis, delta):
        if delta == 0.0:
            return
        self.pos[axis] += delta
        mn, mx = self.aabb()
        for b in self.world.boxes:
            if not b.solid or not aabb_overlap(mn, mx, b.min, b.max):
                continue
            if b.kind == "lava":
                self.dead = True
            if b.kind == "goal":
                self.finished = True
            if axis != 1 and self.on_ground and b.max[1] - self.pos[1] <= STEP_HEIGHT:
                step_pos = self.pos.copy()
                step_pos[1] = b.max[1] + 0.001
                if self.space_free(step_pos, self.height):
                    self.pos = step_pos
                    mn, mx = self.aabb()
                    continue
            if delta > 0:
                self.pos[axis] = b.min[axis] - (self.height if axis == 1 else HALF_W) - EPS * 2
                normal = -1.0
            else:
                self.pos[axis] = b.max[axis] + (0.0 if axis == 1 else HALF_W) + EPS * 2
                normal = 1.0
            if axis == 1:
                if delta < 0:
                    self.on_ground = True
                    self.ground_box = b
                self.vel[1] = 0.0 if delta < 0 or self.vel[1] > 0 else self.vel[1]
            else:
                n = np.zeros(3)
                n[axis] = normal
                self._hits.append((b, n))
                self.vel[axis] = 0.0
            mn, mx = self.aabb()

    def _post_move(self, inp, wish, wish_amt, pre_vel, was_ground):
        if self.on_ground and not was_ground:
            impact = pre_vel[1]
            if impact < HARD_LANDING_VY:
                if self.crouch_buf > 0 or inp.crouch_held:
                    self.roll_timer = 0.45
                    self.land_dip = 0.35
                    self.events.add("roll")
                    self.crouch_buf = 0
                else:
                    self.vel[[0, 2]] *= 0.45
                    self.land_dip = 0.3
                    self.events.add("hardland")
            elif impact < -4:
                self.land_dip = min(0.18, -impact * 0.012)
            if self.state == "normal" and inp.crouch_held and self.speed_h >= SLIDE_MIN_START:
                self.crouch_buf = BUFFER_TIME
            self.last_wall_normal = None
        if was_ground and not self.on_ground and self.vel[1] <= 0 and self.state != "climb":
            self.coyote = COYOTE_TIME
        if self.on_ground:
            self._end_wallrun()
        if self.roll_timer > 0:
            self.land_dip = 0.35 * (self.roll_timer / 0.45)

        if self._hits and self._try_ledge(inp, wish, pre_vel):
            return

        if self.state == "normal" and not self.on_ground and self.height == STAND_H:
            above_floor = (self.vel[1] > 0.4 or
                           self.space_free(self.pos - np.array([0.0, 0.16, 0.0]), self.height))
            if above_floor:
                n, _ = self.touching_wall()
                if n is not None:
                    same_wall = (self.last_wall_normal is not None and self.wall_cooldown > 0
                                 and np.dot(n, self.last_wall_normal) > 0.85)
                    if not same_wall and self.vel[1] > -12.0:
                        self._start_wallrun(n)

        target_roll = 0.0
        if self.state == "wallrun":
            _, _, right = look_vectors(self.yaw, 0)
            target_roll = float(np.dot(self.wall_normal, right)) * math.radians(15)
        elif self.state == "slide":
            target_roll = math.radians(-3.5)
        self.cam_roll += (target_roll - self.cam_roll) * 0.12

        if self.pos[1] < self.world.kill_y:
            self.dead = True

    def _update_jump_pads(self):
        if self.boost_cd > 0:
            return
        mn, mx = self.aabb()
        for pad in getattr(self.world, "jump_pads", []):
            if aabb_overlap(mn, mx, pad.box.min, pad.box.max):
                self.vel[1] = max(self.vel[1], pad.boost_vy)
                if pad.boost_fwd:
                    _, flat_fwd, _ = look_vectors(self.yaw, 0.0)
                    self.vel[0] += flat_fwd[0] * pad.boost_fwd
                    self.vel[2] += flat_fwd[2] * pad.boost_fwd
                self.on_ground = False
                self.boost_cd = 0.35
                self.events.add("boostpad")
                break

    def _update_combat_world(self, dt, world_time):
        p_center = self.pos + np.array([0.0, self.height * 0.55, 0.0])

        # 1. Dynamic Moving Cybernetic Gangsters & Goons (patrol + tactical strafing + combat banter!)
        for idx, e in enumerate(self.enemies):
            if not e.alive:
                e.death_timer = max(0.0, e.death_timer - dt)
                continue
            eye = e.eye()
            to_p = p_center - eye
            dist = float(np.linalg.norm(to_p))
            e.cooldown = max(0.0, e.cooldown - dt)
            e.strafe_timer -= dt
            if e.strafe_timer <= 0.0:
                e.strafe_dir = -e.strafe_dir
                e.strafe_timer = 1.1 + ((idx * 37 + int(world_time * 10)) % 14) * 0.12

            b_x0, b_x1, b_z0, b_z1 = e.bounds or (e.pos[0] - 1.5, e.pos[0] + 1.5, e.pos[2] - 1.5, e.pos[2] + 1.5)
            has_sight = dist < ENEMY_DETECT_RANGE and self.has_los(eye, p_center)
            e.moving = False

            if has_sight:
                e.facing = math.atan2(to_p[0], to_p[2])
                if not e.spotted:
                    e.spotted = True
                    self.events.add("gangster_spot")

                # Tactical combat movement: strafe sideways & backpedal if player rushes close!
                flat_to = np.array([to_p[0], 0.0, to_p[2]], dtype=float)
                f_len = float(np.linalg.norm(flat_to))
                if f_len > 1e-4:
                    fwd_e = flat_to / f_len
                    right_e = np.array([-fwd_e[2], 0.0, fwd_e[0]], dtype=float)
                    spd = 3.4 if e.kind == "goon" else 2.8
                    move_v = right_e * (e.strafe_dir * spd)
                    if f_len < 7.5:
                        move_v -= fwd_e * (spd * 0.65)
                    elif f_len > 18.0:
                        move_v += fwd_e * (spd * 0.55)
                    nx = max(b_x0, min(b_x1, e.pos[0] + move_v[0] * dt))
                    nz = max(b_z0, min(b_z1, e.pos[2] + move_v[2] * dt))
                    if abs(nx - e.pos[0]) + abs(nz - e.pos[2]) < 1e-4:
                        e.strafe_dir = -e.strafe_dir
                    else:
                        e.pos[0], e.pos[2] = nx, nz
                        e.moving = True
                        e.walk_phase += dt * 9.5

                # Frequent combat banter while hunting & strafing
                e.taunt_timer -= dt
                if e.taunt_timer <= 0.0 and dist < 30.0:
                    e.taunt_timer = 2.6 + (idx % 3) * 0.8
                    self.events.add("gangster_taunt")

                if e.cooldown <= 0.0:
                    prev_aim = e.aim_timer
                    e.aim_timer += dt
                    if prev_aim < ENEMY_AIM_TIME * 0.5 <= e.aim_timer:
                        self.events.add("incoming_fire")
                    if e.aim_timer >= ENEMY_AIM_TIME:
                        e.aim_timer = 0.0
                        e.cooldown = ENEMY_COOLDOWN
                        d = to_p / max(dist, 1e-4)
                        self.projectiles.append(Projectile(
                            pos=eye + d * 0.65,
                            vel=d * BOLT_SPEED,
                            friendly=False,
                            life=3.2,
                            owner_idx=idx,
                            kind="bolt",
                        ))
                        self.events.add("enemy_shot")
            else:
                # Patrol along their rooftop/building corridor!
                e.aim_timer = max(0.0, e.aim_timer - dt * 2.0)
                span_x = b_x1 - b_x0
                span_z = b_z1 - b_z0
                if max(span_x, span_z) > 1.0:
                    pspd = 2.1
                    if span_x >= span_z:
                        nx = e.pos[0] + e.strafe_dir * pspd * dt
                        if nx <= b_x0 or nx >= b_x1:
                            e.strafe_dir = -e.strafe_dir
                            nx = max(b_x0, min(b_x1, nx))
                        e.pos[0] = nx
                        e.facing = math.pi / 2 if e.strafe_dir > 0 else -math.pi / 2
                    else:
                        nz = e.pos[2] + e.strafe_dir * pspd * dt
                        if nz <= b_z0 or nz >= b_z1:
                            e.strafe_dir = -e.strafe_dir
                            nz = max(b_z0, min(b_z1, nz))
                        e.pos[2] = nz
                        e.facing = 0.0 if e.strafe_dir > 0 else math.pi
                    e.moving = True
                    e.walk_phase += dt * 6.5

        # 2. Plasma bolts
        alive_proj = []
        for proj in self.projectiles:
            proj.life -= dt
            if proj.life <= 0:
                continue
            prev = proj.pos.copy()
            proj.pos = proj.pos + proj.vel * dt
            step = proj.pos - prev
            step_len = float(np.linalg.norm(step))
            if step_len > 1e-5:
                d = step / step_len
                hit_wall = any(
                    b.solid and (t := ray_box(prev, d, b)) is not None and t <= step_len
                    for b in self.world.boxes
                )
                if hit_wall:
                    self._spawn_sparks(proj.pos, 6, (1.0, 0.45, 0.15), speed=6.0, size=0.06, life=0.22)
                    continue

            if proj.friendly:
                hit_enemy = False
                hit_r = 0.55 if proj.kind == "shuriken" else 0.35
                for e in self.enemies:
                    if e.alive and float(np.linalg.norm(proj.pos - e.center())) < e.radius() + hit_r:
                        if self._is_front_shielded(e, prev):
                            self._spawn_sparks(proj.pos, 14, (0.15, 0.90, 1.00), speed=9.5, size=0.08, life=0.28)
                            self.events.add("shield_block")
                        else:
                            self._kill_enemy(e)
                            if proj.kind == "shuriken":
                                self.events.add("shuriken_kill")
                        hit_enemy = True
                        break
                if hit_enemy:
                    continue
            else:
                if segment_point_dist(prev, proj.pos, p_center) < 0.58:
                    self.dead = True
                    continue
            alive_proj.append(proj)
        self.projectiles = alive_proj

        # 3. Security Lasers
        for las in getattr(self.world, "lasers", []):
            p0, p1 = las.endpoints(world_time)
            if segment_point_dist(p0, p1, p_center) < 0.46:
                self.dead = True
                break

    def _update_particles(self, dt):
        kept = []
        for pt in self.particles:
            pt.life -= dt
            if pt.life <= 0:
                continue
            pt.vel[1] -= 14.0 * dt
            pt.pos = pt.pos + pt.vel * dt
            kept.append(pt)
        self.particles = kept[-90:]


def _rotate_towards(v2, target2, max_angle):
    n = np.linalg.norm(v2)
    if n < 1e-6:
        return v2
    cur = math.atan2(v2[1], v2[0])
    tgt = math.atan2(target2[1], target2[0])
    d = (tgt - cur + math.pi) % (2 * math.pi) - math.pi
    if abs(d) > math.radians(100):
        return v2
    cur += max(-max_angle, min(max_angle, d))
    return np.array([math.cos(cur) * n, math.sin(cur) * n])