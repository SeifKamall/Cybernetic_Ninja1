"""Unified keyboard+mouse and gamepad input.

Every frame `poll()` returns an InputState snapshot. "pressed" flags are true only
on the frame a button goes down; "held" flags stay true while it is down.
Supports Ghostrunner controls + clean mouse/keyboard Start Menu & Settings navigation:
  - WASD / Left Stick: Move
  - Mouse / Right Stick: Look
  - Space / A: Jump (coyote time + jump buffer)
  - Left Mouse: Cyber-Katana Slash / Bullet Deflect (in-game) or Menu Click
  - Shift / Q / X / LB: Tap = Dash, Hold in mid-air = Sensory Boost (slow-mo)
  - Ctrl / C / B: Crouch / Slide
  - E / Right Mouse / RB / RT: Gap Jammer (Grapple Hook)
  - F / Middle Mouse / Y: Tempest Cyber Shockwave (when Focus is full)
  - R / Back: Instant Checkpoint Respawn
"""
from dataclasses import dataclass
import math
import pygame

# --- Tunables --------------------------------------------------------------
MOUSE_SENS = 0.0022          # radians per pixel
PAD_LOOK_SPEED = 3.2         # radians per second at full stick
STICK_DEADZONE = 0.18        # radial deadzone for both sticks
TRIGGER_THRESHOLD = 0.45     # trigger axis value treated as "pressed"

# Standard XInput layout as reported by SDL2 / pygame-ce on Windows.
PAD_AXIS = {"lx": 0, "ly": 1, "rx": 2, "ry": 3, "lt": 4, "rt": 5}
PAD_BTN = {"a": 0, "b": 1, "x": 2, "y": 3, "lb": 4, "rb": 5,
           "back": 6, "start": 7, "ls": 8, "rs": 9}

# HUD prompt labels: action -> (keyboard/mouse label, gamepad label)
PROMPTS = {
    "move":    ("WASD", "Left Stick"),
    "look":    ("Mouse", "Right Stick"),
    "jump":    ("Space", "A"),
    "crouch":  ("Ctrl / C", "B"),
    "dash":    ("Shift / Q", "X / LB"),
    "slash":   ("Left Mouse", "RT"),
    "grapple": ("E / Right Mouse", "RB"),
    "ability": ("F / Mid Mouse", "Y"),
    "shuriken": ("G / V", "LB"),
    "restart": ("R", "Back"),
    "next":    ("Enter", "A"),
    "pause":   ("Esc", "Start"),
}


@dataclass
class InputState:
    move_x: float = 0.0
    move_y: float = 0.0
    look_dx: float = 0.0
    look_dy: float = 0.0
    jump_pressed: bool = False
    jump_held: bool = False
    crouch_pressed: bool = False
    crouch_held: bool = False
    dash_pressed: bool = False
    dash_held: bool = False
    slash_pressed: bool = False
    ability_pressed: bool = False
    shuriken_pressed: bool = False
    grapple_pressed: bool = False
    grapple_held: bool = False
    restart_pressed: bool = False
    pause_pressed: bool = False
    confirm_pressed: bool = False
    level_select: int = 0
    quit: bool = False
    device: str = "kbm"
    # Menu navigation helpers
    mouse_pos: tuple = (0, 0)
    mouse_clicked: bool = False
    mouse_down: bool = False
    menu_up: bool = False
    menu_down: bool = False
    menu_left: bool = False
    menu_right: bool = False


def _radial_deadzone(x, y, dz):
    mag = math.hypot(x, y)
    if mag < dz:
        return 0.0, 0.0
    scaled = min(1.0, (mag - dz) / (1.0 - dz))
    return x / mag * scaled, y / mag * scaled


class InputHandler:
    def __init__(self):
        pygame.joystick.init()
        self.pads = {}
        for i in range(pygame.joystick.get_count()):
            self._add_pad(i)
        self.device = "kbm"
        self._prev_pad = {}
        self.mouse_captured = False
        self.invert_y = False

    def _add_pad(self, index):
        try:
            js = pygame.joystick.Joystick(index)
            self.pads[js.get_instance_id()] = js
        except pygame.error:
            pass

    def capture_mouse(self, on: bool):
        self.mouse_captured = on
        pygame.event.set_grab(on)
        pygame.mouse.set_visible(not on)
        pygame.mouse.get_rel()

    def prompt(self, action):
        kbm, pad = PROMPTS[action]
        return pad if self.device == "pad" else kbm

    def _pad_buttons(self, js):
        def btn(name):
            idx = PAD_BTN[name]
            return idx < js.get_numbuttons() and js.get_button(idx)

        def axis(name):
            idx = PAD_AXIS[name]
            return js.get_axis(idx) if idx < js.get_numaxes() else -1.0

        return {
            "jump": btn("a"),
            "crouch": btn("b"),
            "dash": btn("x") or btn("lb"),
            "slash": axis("rt") > TRIGGER_THRESHOLD,
            "grapple": btn("rb") or axis("lt") > TRIGGER_THRESHOLD,
            "ability": btn("y"),
            "restart": btn("back"),
            "pause": btn("start"),
            "confirm": btn("a"),
        }

    def poll(self, dt: float, in_menu: bool = False) -> InputState:
        s = InputState()
        s.mouse_pos = pygame.mouse.get_pos()
        s.mouse_down = bool(pygame.mouse.get_pressed()[0])
        kb_pressed = set()
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                s.quit = True
            elif e.type == pygame.KEYDOWN:
                self.device = "kbm"
                kb_pressed.add(e.key)
            elif e.type == pygame.MOUSEBUTTONDOWN:
                self.device = "kbm"
                if e.button == 3:
                    s.grapple_pressed = True
                elif e.button == 2:
                    s.ability_pressed = True
                elif e.button == 1:
                    s.mouse_clicked = True
                    if not in_menu:
                        if not self.mouse_captured:
                            self.capture_mouse(True)
                        else:
                            s.slash_pressed = True
            elif e.type == pygame.MOUSEMOTION and self.mouse_captured:
                if abs(e.rel[0]) + abs(e.rel[1]) > 2:
                    self.device = "kbm"
            elif e.type == pygame.JOYDEVICEADDED:
                self._add_pad(e.device_index)
            elif e.type == pygame.JOYDEVICEREMOVED:
                self.pads.pop(e.instance_id, None)
                self._prev_pad.pop(e.instance_id, None)
            elif e.type in (pygame.JOYBUTTONDOWN,):
                self.device = "pad"

        keys = pygame.key.get_pressed()
        mods = pygame.key.get_mods()

        # Keyboard + mouse ---------------------------------------------------
        kx = (keys[pygame.K_d] or keys[pygame.K_RIGHT]) - (keys[pygame.K_a] or keys[pygame.K_LEFT])
        ky = (keys[pygame.K_w] or keys[pygame.K_UP]) - (keys[pygame.K_s] or keys[pygame.K_DOWN])
        if kx and ky:
            kx *= 0.7071
            ky *= 0.7071
        s.move_x, s.move_y = float(kx), float(ky)
        if self.mouse_captured and not in_menu:
            mx, my = pygame.mouse.get_rel()
            s.look_dx = mx * MOUSE_SENS
            s.look_dy = -my * MOUSE_SENS * (-1 if self.invert_y else 1)

        crouch_keys = (pygame.K_LCTRL, pygame.K_RCTRL, pygame.K_c)
        dash_keys = (pygame.K_LSHIFT, pygame.K_RSHIFT, pygame.K_q)
        s.jump_pressed = pygame.K_SPACE in kb_pressed
        s.jump_held = bool(keys[pygame.K_SPACE])
        s.crouch_pressed = any(k in kb_pressed for k in crouch_keys)
        s.crouch_held = bool(keys[pygame.K_c] or (mods & pygame.KMOD_CTRL))
        s.dash_pressed = any(k in kb_pressed for k in dash_keys)
        s.dash_held = bool(keys[pygame.K_q] or (mods & pygame.KMOD_SHIFT))
        s.ability_pressed = s.ability_pressed or (pygame.K_f in kb_pressed)
        s.shuriken_pressed = (pygame.K_g in kb_pressed) or (pygame.K_v in kb_pressed)
        s.grapple_pressed = s.grapple_pressed or pygame.K_e in kb_pressed
        s.grapple_held = bool(keys[pygame.K_e] or pygame.mouse.get_pressed()[2])
        s.restart_pressed = pygame.K_r in kb_pressed
        s.pause_pressed = pygame.K_ESCAPE in kb_pressed
        s.confirm_pressed = pygame.K_RETURN in kb_pressed or pygame.K_KP_ENTER in kb_pressed
        s.menu_up = pygame.K_UP in kb_pressed or pygame.K_w in kb_pressed
        s.menu_down = pygame.K_DOWN in kb_pressed or pygame.K_s in kb_pressed
        s.menu_left = pygame.K_LEFT in kb_pressed or pygame.K_a in kb_pressed
        s.menu_right = pygame.K_RIGHT in kb_pressed or pygame.K_d in kb_pressed
        for n in range(1, 10):
            if getattr(pygame, f"K_{n}") in kb_pressed:
                s.level_select = n
        if s.move_x or s.move_y:
            self.device = "kbm"

        # Gamepads -----------------------------------------------------------
        for iid, js in list(self.pads.items()):
            try:
                n_axes = js.get_numaxes()
                lx = js.get_axis(PAD_AXIS["lx"]) if n_axes > 1 else 0.0
                ly = js.get_axis(PAD_AXIS["ly"]) if n_axes > 1 else 0.0
                rx = js.get_axis(PAD_AXIS["rx"]) if n_axes > 3 else 0.0
                ry = js.get_axis(PAD_AXIS["ry"]) if n_axes > 3 else 0.0
                buttons = self._pad_buttons(js)
            except pygame.error:
                continue
            lx, ly = _radial_deadzone(lx, ly, STICK_DEADZONE)
            rx, ry = _radial_deadzone(rx, ry, STICK_DEADZONE)
            prev = self._prev_pad.get(iid, {})
            pressed = {k: v and not prev.get(k, False) for k, v in buttons.items()}
            self._prev_pad[iid] = buttons

            if lx or ly or rx or ry or any(buttons.values()):
                self.device = "pad"
            if lx or ly:
                s.move_x, s.move_y = lx, -ly
            if rx or ry and not in_menu:
                cx = math.copysign(abs(rx) ** 2.2, rx)
                cy = math.copysign(abs(ry) ** 2.2, ry)
                s.look_dx += cx * PAD_LOOK_SPEED * dt
                s.look_dy += -cy * PAD_LOOK_SPEED * 0.75 * dt * (-1 if self.invert_y else 1)
            s.jump_pressed |= pressed["jump"]
            s.jump_held |= buttons["jump"]
            s.crouch_pressed |= pressed["crouch"]
            s.crouch_held |= buttons["crouch"]
            s.dash_pressed |= pressed["dash"]
            s.dash_held |= buttons["dash"]
            s.slash_pressed |= pressed["slash"]
            s.ability_pressed |= pressed["ability"]
            s.grapple_pressed |= pressed["grapple"]
            s.grapple_held |= buttons["grapple"]
            s.restart_pressed |= pressed["restart"]
            s.pause_pressed |= pressed["pause"]
            s.confirm_pressed |= pressed["confirm"]

        s.device = self.device
        return s