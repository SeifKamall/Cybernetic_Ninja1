"""Ghostrunner-inspired cyberpunk first-person parkour & cyber-katana action.
Run:  python main.py
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pygame

from audio import SoundBank
from input_handler import InputHandler
from levels import LEVELS
from physics import Player, aabb_overlap, DASH_CHARGES, SHURIKEN_MAX
from renderer import Renderer
from voices import VoiceEngine

WIDTH, HEIGHT = 1280, 720
BEST_FILE = Path(__file__).with_name("best_times.json")
SETTINGS_FILE = Path(__file__).with_name("settings.json")
PHYSICS_STEP = 1 / 120

WHITE = (245, 248, 255)
DIM = (170, 188, 210)
RED = (255, 52, 68)
BLUE = (45, 175, 255)
CYAN = (36, 245, 255)
YELLOW = (255, 215, 40)
GREEN = (55, 245, 130)
MAGENTA = (255, 70, 185)
AMBER = (255, 155, 45)

DEFAULT_SETTINGS = {
    "profanity_filter": False,
    "music_vol": 0.55,
    "sfx_vol": 0.75,
    "voice_vol": 0.85,
    "invert_y": False,
}

EVENT_LABELS = {
    "vault": "VAULT", "climb": "CLIMB", "slide": "SLIDE", "dash": "DASH",
    "wallrun": "WALLRUN", "walljump": "WALLJUMP", "grapple": "GAP JAMMER",
    "grapple_launch": "ZIP LAUNCH", "roll": "ROLL", "slidejump": "SLIDE JUMP",
    "hardland": "HARD LANDING", "kill": "ELIMINATED", "deflect": "DEFLECT!",
    "tempest": "TEMPEST!", "boostpad": "UPDRAFT", "slowmo_start": "SENSORY BOOST",
    "shuriken": "SHURIKEN", "shuriken_kill": "SHURIKEN KILL!", "shield_block": "SHIELD BLOCKED — FLANK OR TEMPEST!",
}


def fmt_time(t):
    if t is None:
        return "--:--.--"
    return f"{int(t // 60):02d}:{t % 60:05.2f}"


def load_best():
    try:
        return json.loads(BEST_FILE.read_text())
    except (OSError, ValueError):
        return {}


def load_settings():
    cfg = dict(DEFAULT_SETTINGS)
    try:
        raw = json.loads(SETTINGS_FILE.read_text())
        if isinstance(raw, dict):
            for k, v in DEFAULT_SETTINGS.items():
                if k in raw:
                    cfg[k] = type(v)(raw[k])
    except (OSError, ValueError, TypeError):
        pass
    return cfg


def save_settings(cfg):
    try:
        SETTINGS_FILE.write_text(json.dumps(cfg, indent=2))
    except OSError:
        pass


class Game:
    def __init__(self):
        pygame.init()
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
        if sys.platform == "darwin":
            pygame.display.gl_set_attribute(pygame.GL_CONTEXT_FORWARD_COMPATIBLE_FLAG, True)
        pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
        flags = pygame.OPENGL | pygame.DOUBLEBUF
        try:
            pygame.display.set_mode((WIDTH, HEIGHT), flags, vsync=1)
        except pygame.error:
            pygame.display.set_mode((WIDTH, HEIGHT), flags)
        pygame.display.set_caption("GHOSTRUNNER // DHARMA PROTOCOL")

        self.settings = load_settings()
        self.renderer = Renderer((WIDTH, HEIGHT))
        self.input = InputHandler()
        self.input.invert_y = self.settings["invert_y"]
        self.audio = SoundBank(
            music_vol=self.settings["music_vol"],
            sfx_vol=self.settings["sfx_vol"],
        )
        self.voices = VoiceEngine(
            voice_vol=self.settings["voice_vol"],
            profanity_filter=self.settings["profanity_filter"],
        )

        self.hud = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        mono = "consolas,menlo,dejavusansmono,couriernew"
        self.font_title = pygame.font.SysFont(mono, 54, bold=True)
        self.font_big = pygame.font.SysFont(mono, 40, bold=True)
        self.font_mid = pygame.font.SysFont(mono, 22, bold=True)
        self.font_small = pygame.font.SysFont(mono, 15, bold=True)

        self.best = load_best()
        self.clock = pygame.time.Clock()
        self.time = 0.0
        self.menu_time = 0.0
        self.fov = 84.0

        # Screen state machine: menu | sectors | settings | playing | paused | finished
        self.screen = "menu"
        self.settings_return = "menu"
        self.menu_idx = 0
        self.sector_idx = 0
        self.settings_idx = 0
        self.pause_idx = 0
        self.finish_idx = 0
        self.drag_slider = None
        self.running = True

        # Pre-load Sector 1 for the live animated Start Menu skyline backdrop
        self.load_level(0, speak=False)
        self.input.capture_mouse(False)

    # -- settings helpers ----------------------------------------------------
    def apply_settings(self):
        self.audio.set_music_volume(self.settings["music_vol"])
        self.audio.set_sfx_volume(self.settings["sfx_vol"])
        self.voices.set_volume(self.settings["voice_vol"])
        self.voices.set_profanity_filter(self.settings["profanity_filter"])
        self.input.invert_y = self.settings["invert_y"]
        save_settings(self.settings)

    # -- level flow ----------------------------------------------------------
    def load_level(self, index, speak=True):
        self.level_index = index
        self.level = LEVELS[index]()
        self.renderer.load_level(self.level)
        self.player = Player(self.level, self.level.spawn, self.level.spawn_yaw)
        self.restart(speak=speak)

    def _speak_tutorial_step(self):
        if self.level.tutorial and self.step < len(self.level.tutorial):
            st = self.level.tutorial[self.step]
            key_lbl = self.input.prompt(st.action) if st.action else ""
            msg = st.text.format(key=key_lbl)
            self.voices.say_tutorial(msg, event_key=st.event)

    def restart(self, speak=True):
        self.player.reset(self.level.spawn, self.level.spawn_yaw)
        self.respawn = (self.level.spawn, self.level.spawn_yaw)
        self.reached_checkpoints = set()
        self.cleared_enemies = set()
        self.elapsed = 0.0
        self.timer_running = False
        self.finished = False
        self.new_best = False
        self.peak_speed = 0.0
        self.deaths = 0
        self.kills = 0
        self.combo = 0
        self.combo_timer = 0.0
        self.step = 0
        self.look_accum = 0.0
        self.feed = []
        self.death_flash = 0.0
        self.hit_flash = 0.0
        if speak:
            if self.level.tutorial:
                self._speak_tutorial_step()
            else:
                self.voices.say_start()

    def start_playing(self, level_idx=None):
        if level_idx is not None:
            self.load_level(level_idx, speak=True)
        else:
            self.restart(speak=True)
        self.screen = "playing"
        self.input.capture_mouse(True)

    def respawn_player(self):
        """Instant Ghostrunner zero-delay checkpoint respawn."""
        spawn, yaw = self.respawn
        self.deaths += 1
        self.combo = 0
        self.combo_timer = 0.0
        self.player.reset(spawn, yaw, cleared_enemies=self.cleared_enemies)
        self.death_flash = 0.52
        self.audio.play("death")
        if self.deaths % 2 == 1:
            self.voices.say_respawn()

    def finish(self):
        self.finished = True
        self.screen = "finished"
        self.finish_idx = 0
        self.timer_running = False
        self.audio.play("goal")
        self.voices.say_clear()
        key = self.level.name
        prev = self.best.get(key)
        if prev is None or self.elapsed < prev:
            self.best[key] = round(self.elapsed, 3)
            self.new_best = True
            try:
                BEST_FILE.write_text(json.dumps(self.best, indent=2))
            except OSError:
                pass
        self.input.capture_mouse(False)

    # -- main loop -----------------------------------------------------------
    def run(self):
        while self.running:
            real_dt = min(self.clock.tick(240) / 1000.0, 0.05)
            in_menu = self.screen != "playing"
            inp = self.input.poll(real_dt, in_menu=in_menu)
            if inp.quit:
                break
            self.menu_time += real_dt
            self.voices.tick(real_dt)

            if self.screen == "playing":
                self._handle_playing_meta(inp)
                if self.screen == "playing":
                    self.simulate(inp, real_dt)
            elif self.screen == "menu":
                self._update_start_menu(inp)
            elif self.screen == "sectors":
                self._update_sector_menu(inp)
            elif self.screen == "settings":
                self._update_settings_menu(inp)
            elif self.screen == "paused":
                self._update_pause_menu(inp)
            elif self.screen == "finished":
                self._update_finish_menu(inp)

            self.draw(inp, real_dt)
            pygame.display.flip()
        pygame.quit()

    def _handle_playing_meta(self, inp):
        if inp.level_select and inp.level_select <= len(LEVELS):
            self.start_playing(inp.level_select - 1)
            return
        if inp.restart_pressed:
            self.restart(speak=False)
            self.input.capture_mouse(True)
            return
        if inp.pause_pressed:
            self.screen = "paused"
            self.pause_idx = 0
            self.input.capture_mouse(False)

    # -- menu controllers ----------------------------------------------------
    def _menu_rects(self, count, top_y=310, w=380, h=52, gap=14):
        cx = WIDTH // 2
        return [pygame.Rect(cx - w // 2, top_y + i * (h + gap), w, h) for i in range(count)]

    def _update_start_menu(self, inp):
        items = ["PLAY", "SELECT SECTOR", "SETTINGS", "QUIT"]
        rects = self._menu_rects(len(items), top_y=320)
        if inp.menu_up:
            self.menu_idx = (self.menu_idx - 1) % len(items)
            self.audio.play("click")
        elif inp.menu_down:
            self.menu_idx = (self.menu_idx + 1) % len(items)
            self.audio.play("click")

        activate = inp.confirm_pressed
        for i, r in enumerate(rects):
            if r.collidepoint(inp.mouse_pos):
                if self.menu_idx != i:
                    self.menu_idx = i
                if inp.mouse_clicked:
                    activate = True

        if activate:
            self.audio.play("click")
            if self.menu_idx == 0:
                self.start_playing(self.level_index)
            elif self.menu_idx == 1:
                self.sector_idx = self.level_index
                self.screen = "sectors"
            elif self.menu_idx == 2:
                self.settings_return = "menu"
                self.settings_idx = 0
                self.screen = "settings"
            elif self.menu_idx == 3:
                self.running = False

    def _update_sector_menu(self, inp):
        count = len(LEVELS) + 1  # + BACK
        rects = self._menu_rects(count, top_y=215, w=560, h=56, gap=12)
        if inp.pause_pressed:
            self.audio.play("click")
            self.screen = "menu"
            return
        if inp.menu_up:
            self.sector_idx = (self.sector_idx - 1) % count
            self.audio.play("click")
        elif inp.menu_down:
            self.sector_idx = (self.sector_idx + 1) % count
            self.audio.play("click")

        activate = inp.confirm_pressed
        for i, r in enumerate(rects):
            if r.collidepoint(inp.mouse_pos):
                self.sector_idx = i
                if inp.mouse_clicked:
                    activate = True

        if activate:
            self.audio.play("click")
            if self.sector_idx < len(LEVELS):
                self.start_playing(self.sector_idx)
            else:
                self.screen = "menu"

    def _settings_rows(self):
        return [
            ("profanity_filter", "GANGSTER CURSE FILTER", "toggle"),
            ("music_vol",        "SOUNDTRACK VOLUME",     "slider"),
            ("sfx_vol",          "MAIN VFX / SFX VOLUME", "slider"),
            ("voice_vol",        "AI & GANGSTER VOICES",  "slider"),
            ("invert_y",         "INVERT MOUSE Y",        "toggle"),
            ("back",             "BACK",                  "button"),
        ]

    def _update_settings_menu(self, inp):
        rows = self._settings_rows()
        rects = self._menu_rects(len(rows), top_y=220, w=660, h=54, gap=12)
        if inp.pause_pressed:
            self.audio.play("click")
            self.screen = self.settings_return
            return
        if inp.menu_up:
            self.settings_idx = (self.settings_idx - 1) % len(rows)
            self.audio.play("click")
        elif inp.menu_down:
            self.settings_idx = (self.settings_idx + 1) % len(rows)
            self.audio.play("click")

        if not inp.mouse_down:
            self.drag_slider = None

        # Keyboard adjustment for selected row
        key, _, kind = rows[self.settings_idx]
        if kind == "slider":
            if inp.menu_left:
                self.settings[key] = round(max(0.0, self.settings[key] - 0.05), 2)
                self.apply_settings()
                self.audio.play("click")
            elif inp.menu_right:
                self.settings[key] = round(min(1.0, self.settings[key] + 0.05), 2)
                self.apply_settings()
                self.audio.play("click")
        elif kind == "toggle":
            if inp.confirm_pressed or inp.menu_left or inp.menu_right:
                self.settings[key] = not self.settings[key]
                self.apply_settings()
                self.audio.play("click")
        elif kind == "button" and inp.confirm_pressed:
            self.audio.play("click")
            self.screen = self.settings_return
            return

        # Mouse interaction for toggles, sliders & Back button
        for i, (r_key, _, r_kind) in enumerate(rows):
            rect = rects[i]
            slider_rect = pygame.Rect(rect.right - 255, rect.centery - 14, 185, 28)
            if rect.collidepoint(inp.mouse_pos):
                self.settings_idx = i
                if inp.mouse_clicked:
                    if r_kind == "toggle":
                        self.settings[r_key] = not self.settings[r_key]
                        self.apply_settings()
                        self.audio.play("click")
                    elif r_kind == "slider":
                        self.drag_slider = (i, r_key, slider_rect)
                        self.audio.play("click")
                    elif r_kind == "button":
                        self.audio.play("click")
                        self.screen = self.settings_return
                        return

        if self.drag_slider is not None and inp.mouse_down:
            _, s_key, s_rect = self.drag_slider
            frac = (inp.mouse_pos[0] - s_rect.x) / max(1, s_rect.w)
            val = round(max(0.0, min(1.0, frac)), 2)
            if abs(val - self.settings[s_key]) >= 0.01:
                self.settings[s_key] = val
                self.apply_settings()

    def _update_pause_menu(self, inp):
        items = ["RESUME", "SETTINGS", "RESTART SECTOR", "MAIN MENU", "QUIT"]
        rects = self._menu_rects(len(items), top_y=250, w=380, h=50, gap=12)
        if inp.pause_pressed:
            self.screen = "playing"
            self.input.capture_mouse(True)
            return
        if inp.menu_up:
            self.pause_idx = (self.pause_idx - 1) % len(items)
            self.audio.play("click")
        elif inp.menu_down:
            self.pause_idx = (self.pause_idx + 1) % len(items)
            self.audio.play("click")

        activate = inp.confirm_pressed
        for i, r in enumerate(rects):
            if r.collidepoint(inp.mouse_pos):
                self.pause_idx = i
                if inp.mouse_clicked:
                    activate = True

        if activate:
            self.audio.play("click")
            if self.pause_idx == 0:
                self.screen = "playing"
                self.input.capture_mouse(True)
            elif self.pause_idx == 1:
                self.settings_return = "paused"
                self.settings_idx = 0
                self.screen = "settings"
            elif self.pause_idx == 2:
                self.start_playing(None)
            elif self.pause_idx == 3:
                self.screen = "menu"
                self.menu_idx = 0
                self.input.capture_mouse(False)
            elif self.pause_idx == 4:
                self.running = False

    def _update_finish_menu(self, inp):
        items = [
            "NEXT SECTOR" if self.level_index + 1 < len(LEVELS) else "REPLAY FROM SECTOR 1",
            "RETRY SECTOR",
            "MAIN MENU",
        ]
        rects = self._menu_rects(len(items), top_y=420, w=380, h=50, gap=12)
        if inp.restart_pressed:
            self.start_playing(None)
            return
        if inp.menu_up:
            self.finish_idx = (self.finish_idx - 1) % len(items)
            self.audio.play("click")
        elif inp.menu_down:
            self.finish_idx = (self.finish_idx + 1) % len(items)
            self.audio.play("click")

        activate = inp.confirm_pressed
        for i, r in enumerate(rects):
            if r.collidepoint(inp.mouse_pos):
                self.finish_idx = i
                if inp.mouse_clicked:
                    activate = True

        if activate:
            self.audio.play("click")
            if self.finish_idx == 0:
                self.start_playing((self.level_index + 1) % len(LEVELS))
            elif self.finish_idx == 1:
                self.start_playing(None)
            elif self.finish_idx == 2:
                self.screen = "menu"
                self.menu_idx = 0

    # -- simulation ----------------------------------------------------------
    def _play_event_sfx(self, events):
        for ev, sfx in (("kill", "kill"), ("deflect", "deflect"), ("tempest", "tempest"),
                        ("slash", "slash"), ("dash", "dash"), ("slowmo_start", "slowmo"),
                        ("grapple", "grapple"), ("jump", "jump"), ("boostpad", "boostpad"),
                        ("enemy_shot", "shot"), ("shuriken", "shuriken"), ("shield_block", "shield_block")):
            if ev in events:
                self.audio.play(sfx)

    def _trigger_event_voices(self, events):
        # Robotic ear-piece handler warnings & compliments + Gangster cussing/trash-talk
        if "deflect" in events:
            self.voices.say_compliment("deflect")
        elif "kill" in events:
            alive_left = sum(1 for e in self.player.enemies if e.alive)
            if alive_left > 0 and self.kills % 3 == 0:
                self.voices.say_gangster("panic")
            else:
                self.voices.say_compliment("kill")
        elif "incoming_fire" in events:
            self.voices.say_warning()
        elif "gangster_spot" in events:
            self.voices.say_gangster("spot")
        elif "gangster_taunt" in events:
            self.voices.say_gangster("taunt")
        elif "enemy_shot" in events:
            self.voices.say_gangster("shoot")

    def simulate(self, inp, real_dt):
        p = self.player
        if self.input.mouse_captured or inp.device == "pad":
            p.yaw = (p.yaw + inp.look_dx) % (2 * math.pi)
            p.pitch = max(-1.55, min(1.55, p.pitch + inp.look_dy))
            self.look_accum += abs(inp.look_dx) + abs(inp.look_dy)

        if not self.timer_running and self.elapsed == 0.0 and (
                inp.move_x or inp.move_y or inp.jump_pressed or inp.dash_pressed or inp.slash_pressed):
            self.timer_running = True

        # Crisp AAA hitstop freeze-frame on katana slices & deflects
        if p.hitstop > 0.0:
            p.hitstop = max(0.0, p.hitstop - real_dt)
            self.hit_flash = max(0.0, self.hit_flash - real_dt)
            return

        # Sensory Boost time-dilation!
        sim_dt = real_dt * p.time_scale
        self.time += sim_dt

        steps = max(1, math.ceil(sim_dt / PHYSICS_STEP))
        events = set()
        for i in range(steps):
            p.update(inp, sim_dt / steps, world_time=self.time,
                     first_substep=(i == 0), real_dt=real_dt / steps)
            events |= p.events
            if p.dead or p.finished:
                break

        self._play_event_sfx(events)

        if self.timer_running:
            self.elapsed += real_dt
        self.peak_speed = max(self.peak_speed, float(np.linalg.norm(p.vel)))

        prev_focus = getattr(self, "_prev_focus", 0.0)
        if prev_focus < 100.0 <= p.focus:
            self.voices.say_focus_ready()
        self._prev_focus = p.focus

        if "kill" in events:
            self.kills += 1
            self.combo += 1
            self.combo_timer = 3.2
            self.hit_flash = 0.20
        if "deflect" in events:
            self.hit_flash = 0.24
        if self.combo_timer > 0:
            self.combo_timer = max(0.0, self.combo_timer - real_dt)
            if self.combo_timer <= 0:
                self.combo = 0

        self._trigger_event_voices(events)

        for e in events:
            if e in EVENT_LABELS:
                lbl = f"{EVENT_LABELS[e]} x{self.combo}" if (e == "kill" and self.combo > 1) else EVENT_LABELS[e]
                self.feed.append([lbl, 1.25])
        self.feed = [f for f in self.feed[-5:] if f[1] > 0]
        for f in self.feed:
            f[1] -= real_dt
        self.death_flash = max(0.0, self.death_flash - real_dt)
        self.hit_flash = max(0.0, self.hit_flash - real_dt)

        # checkpoints
        mn, mx = p.aabb()
        for idx, (trig, spawn, yaw) in enumerate(self.level.checkpoints):
            if aabb_overlap(mn, mx, trig.min, trig.max):
                self.respawn = (spawn, yaw)
                # Lock all already-eliminated enemies + remove enemies from the section behind this checkpoint
                sp_arr = np.array(spawn, dtype=float)
                fwd_cp = np.array([math.sin(yaw), 0.0, -math.cos(yaw)], dtype=float)
                for ei, en in enumerate(p.enemies):
                    if not en.alive:
                        self.cleared_enemies.add(ei)
                    else:
                        rel = en.pos - sp_arr
                        if float(np.dot(rel, fwd_cp)) < -2.0 or float(np.linalg.norm(rel)) < 14.0:
                            en.alive = False
                            self.cleared_enemies.add(ei)
                if idx not in self.reached_checkpoints:
                    self.reached_checkpoints.add(idx)
                    self.audio.play("checkpoint")
                    self.voices.say_checkpoint()
                    self.feed.append(["CHECKPOINT", 1.1])

        # tutorial progression (speaks each new prompt via Robotic Handler!)
        if self.level.tutorial and self.step < len(self.level.tutorial):
            st = self.level.tutorial[self.step]
            done = any(ev in events for ev in st.event.split("|"))
            done |= st.event == "look" and self.look_accum > 2.0
            done |= st.event == "move" and np.linalg.norm(p.pos - np.array(self.level.spawn)) > 4
            done |= st.event == "finish" and p.finished
            done |= st.pass_z is not None and p.pos[2] < st.pass_z
            if done:
                self.step += 1
                self._speak_tutorial_step()

        if p.finished:
            self.finish()
        elif p.dead:
            self.respawn_player()

    # -- drawing -------------------------------------------------------------
    def draw(self, inp, real_dt):
        if self.screen in ("menu", "sectors") or (self.screen == "settings" and self.settings_return == "menu"):
            self.audio.set_slowmo_mix(0.0)
            self.renderer.draw_menu_backdrop(self.level, self.menu_time)
            self.hud.fill((0, 0, 0, 0))
            if self.screen == "menu":
                self._draw_start_menu()
            elif self.screen == "sectors":
                self._draw_sector_menu()
            else:
                self._draw_settings_menu()
            self.renderer.draw_hud(self.hud)
            return

        p = self.player
        speed = p.speed_h
        target_fov = (84.0 + min(16.0, max(0.0, speed - 9.5) * 1.15)
                      + (8.0 if p.dash_timer > 0 else 0.0)
                      - (6.0 if p.slowmo_active else 0.0))
        self.fov += (target_fov - self.fov) * min(1.0, real_dt * 10.0)

        target = p.grapple_target() if p.state != "grapple" else None
        self.renderer.set_post_effects(
            speed_norm=min(1.0, max(0.0, (speed - 8.5) / 14.0)),
            dash_blend=min(1.0, p.dash_timer / 0.18) if p.dash_timer > 0 else 0.0,
            hit_flash=min(1.0, self.hit_flash / 0.22),
        )
        self.audio.set_slowmo_mix(self.renderer.slowmo_blend)
        self.renderer.draw_world(
            p, self.level, self.time, self.fov,
            reached_checkpoints=self.reached_checkpoints,
            grapple_target=target,
            real_dt=real_dt,
        )
        self.renderer.draw_viewmodel(p, real_dt, inp.look_dx, inp.look_dy, has_grapple_target=(target is not None))
        self.draw_hud(inp, target)
        self.renderer.draw_hud(self.hud)

    def text(self, s, font, color, pos, anchor="topleft", shadow=True):
        surf = font.render(s, True, color)
        rect = surf.get_rect(**{anchor: pos})
        if shadow:
            self.hud.blit(font.render(s, True, (0, 0, 0)), rect.move(2, 2))
        self.hud.blit(surf, rect)
        return rect

    def _draw_button(self, rect, label, selected, sublabel=None, accent=CYAN):
        bg = (14, 24, 42, 225) if selected else (8, 13, 24, 185)
        border = accent if selected else (60, 78, 105, 190)
        pygame.draw.rect(self.hud, bg, rect, border_radius=7)
        pygame.draw.rect(self.hud, border, rect, 2, border_radius=7)
        if selected:
            pygame.draw.rect(self.hud, accent, (rect.x, rect.y + 6, 5, rect.h - 12), border_radius=2)
        if sublabel is None:
            self.text(label, self.font_mid, WHITE if selected else DIM, rect.center, "center")
        else:
            self.text(label, self.font_mid, WHITE if selected else DIM, (rect.x + 22, rect.centery - 11), "midleft")
            self.text(sublabel, self.font_small, accent if selected else (140, 158, 180),
                      (rect.x + 22, rect.centery + 12), "midleft")

    def _draw_start_menu(self):
        h = self.hud
        h.fill((5, 8, 16, 135))
        cx = WIDTH // 2
        # Cyber accent header bar
        pygame.draw.rect(h, CYAN, (cx - 270, 108, 540, 3))
        self.text("GHOSTRUNNER", self.font_title, WHITE, (cx, 124), "midtop")
        self.text("DHARMA PROTOCOL  //  CYBER-NINJA PARKOUR", self.font_small, CYAN, (cx, 186), "midtop")
        pygame.draw.rect(h, (255, 52, 68, 210), (cx - 190, 214, 380, 2))

        items = ["PLAY", "SELECT SECTOR", "SETTINGS", "QUIT"]
        rects = self._menu_rects(len(items), top_y=320)
        for i, (lbl, r) in enumerate(zip(items, rects)):
            self._draw_button(r, lbl, i == self.menu_idx, accent=RED if lbl == "QUIT" else CYAN)

        # Voice Pack Status Badge (guarantees JARVIS + Human Gangsters are active)
        vp_n = getattr(self.voices, "pack_loaded_count", 0)
        if vp_n > 0:
            vp_txt = f"VOICE PACK ACTIVE: {vp_n} STUDIO CLIPS (JARVIS AI + HUMAN GANGSTERS) [{self.voices.pack_source}]"
            vp_col = GREEN
        else:
            vp_txt = "WARNING: voice_pack.zip NOT FOUND IN GAME FOLDER — USING BASIC OS VOICE"
            vp_col = YELLOW
        self.text(vp_txt, self.font_small, vp_col, (cx, HEIGHT - 72), "midtop")

        # Quick status strip at bottom
        filt = "CLEAN" if self.settings["profanity_filter"] else "UNFILTERED"
        info = (f"CURSE FILTER: {filt}   |   MUSIC: {int(self.settings['music_vol']*100)}%   |   "
                f"SFX: {int(self.settings['sfx_vol']*100)}%   |   VOICES: {int(self.settings['voice_vol']*100)}%")
        self.text(info, self.font_small, DIM, (cx, HEIGHT - 44), "midtop")

    def _draw_sector_menu(self):
        h = self.hud
        h.fill((5, 8, 16, 165))
        cx = WIDTH // 2
        self.text("SELECT SECTOR", self.font_big, CYAN, (cx, 118), "midtop")
        self.text("Choose a Dharma Tower rooftop run", self.font_small, DIM, (cx, 168), "midtop")

        rects = self._menu_rects(len(LEVELS) + 1, top_y=215, w=560, h=56, gap=12)
        for i, fn in enumerate(LEVELS):
            lv = fn()
            best = fmt_time(self.best.get(lv.name))
            self._draw_button(rects[i], lv.name, i == self.sector_idx,
                              sublabel=f"{lv.subtitle}   |   BEST {best}")
        self._draw_button(rects[-1], "BACK", self.sector_idx == len(LEVELS), accent=RED)

    def _draw_settings_menu(self):
        h = self.hud
        h.fill((5, 8, 16, 190))
        cx = WIDTH // 2
        self.text("SETTINGS", self.font_big, CYAN, (cx, 118), "midtop")
        self.text("Use Mouse or Arrow Keys  |  Changes apply immediately", self.font_small, DIM, (cx, 168), "midtop")

        rows = self._settings_rows()
        rects = self._menu_rects(len(rows), top_y=220, w=660, h=54, gap=12)

        for i, (key, label, kind) in enumerate(rows):
            rect = rects[i]
            sel = (i == self.settings_idx)
            if kind == "button":
                self._draw_button(rect, label, sel, accent=RED)
                continue

            bg = (14, 24, 42, 230) if sel else (8, 13, 24, 190)
            border = CYAN if sel else (60, 78, 105, 190)
            pygame.draw.rect(h, bg, rect, border_radius=7)
            pygame.draw.rect(h, border, rect, 2, border_radius=7)
            if sel:
                pygame.draw.rect(h, CYAN, (rect.x, rect.y + 6, 5, rect.h - 12), border_radius=2)

            self.text(label, self.font_mid, WHITE if sel else DIM, (rect.x + 22, rect.centery), "midleft")

            if kind == "toggle":
                on = bool(self.settings[key])
                if key == "profanity_filter":
                    val_txt = "ON  [CLEAN]" if on else "OFF [UNFILTERED]"
                    val_col = GREEN if on else AMBER
                else:
                    val_txt = "ON" if on else "OFF"
                    val_col = CYAN if on else DIM
                pill = pygame.Rect(rect.right - 220, rect.centery - 17, 198, 34)
                pygame.draw.rect(h, (18, 28, 46, 220), pill, border_radius=6)
                pygame.draw.rect(h, val_col, pill, 2, border_radius=6)
                self.text(val_txt, self.font_small, val_col, pill.center, "center")
            elif kind == "slider":
                val = float(self.settings[key])
                bar_x, bar_y, bar_w, bar_h = rect.right - 255, rect.centery - 5, 185, 10
                pygame.draw.rect(h, (34, 44, 62, 230), (bar_x, bar_y, bar_w, bar_h), border_radius=5)
                fill_w = int(bar_w * val)
                pygame.draw.rect(h, CYAN if sel else BLUE, (bar_x, bar_y, fill_w, bar_h), border_radius=5)
                knob_x = bar_x + fill_w
                pygame.draw.circle(h, WHITE, (knob_x, rect.centery), 9)
                pygame.draw.circle(h, CYAN, (knob_x, rect.centery), 6)
                self.text(f"{int(round(val * 100)):3d}%", self.font_small, WHITE,
                          (rect.right - 20, rect.centery), "midright")

    def _draw_comms_banner(self):
        """Live animated Ghostrunner earpiece subtitle bar (Robotic Handler / Gangsters)."""
        if self.voices.subtitle_timer <= 0 or not self.voices.subtitle_text:
            return
        h = self.hud
        cx = WIDTH // 2
        is_robot = (self.voices.subtitle_style == "robot")
        accent = CYAN if is_robot else AMBER
        spk = self.voices.subtitle_speaker
        txt = self.voices.subtitle_text

        tw = max(self.font_mid.size(txt)[0], self.font_small.size(spk)[0] + 64)
        bw = min(WIDTH - 120, max(360, tw + 74))
        bh = 62
        bx, by = cx - bw // 2, 118

        pygame.draw.rect(h, (8, 12, 22, 205), (bx, by, bw, bh), border_radius=8)
        pygame.draw.rect(h, accent, (bx, by, 5, bh), border_radius=2)
        pygame.draw.rect(h, (*accent, 110), (bx, by, bw, bh), 1, border_radius=8)

        # Animated earpiece equalizer bars
        for i in range(4):
            bar_h = int(6 + 16 * abs(math.sin(self.menu_time * 11.0 + i * 1.4)))
            pygame.draw.rect(h, accent, (bx + 18 + i * 7, by + 32 - bar_h // 2, 4, bar_h), border_radius=2)

        self.text(spk, self.font_small, accent, (bx + 54, by + 8))
        self.text(txt, self.font_mid, WHITE, (bx + 54, by + 28))

    def _draw_speedlines(self, speed):
        p = self.player
        intensity = max(0.0, (speed - 13.5) / 14.0) + (0.65 if p.dash_timer > 0 else 0.0)
        if intensity <= 0.05:
            return
        cx, cy = WIDTH // 2, HEIGHT // 2
        alpha = min(155, int(120 * intensity))
        col = (40, 245, 255, alpha) if p.dash_timer > 0 else (255, 255, 255, alpha)
        for i in range(18):
            ang = (i / 18.0) * 2.0 * math.pi + (self.time * 1.4 if p.dash_timer > 0 else 0.0)
            r0 = 310 + (i * 37 % 90)
            r1 = 760
            x0, y0 = int(cx + math.cos(ang) * r0), int(cy + math.sin(ang) * r0)
            x1, y1 = int(cx + math.cos(ang) * r1), int(cy + math.sin(ang) * r1)
            pygame.draw.line(self.hud, col, (x0, y0), (x1, y1), 2)

    def _draw_grapple_reticle(self, target):
        sp = self.renderer.project(target)
        if not sp:
            return
        sx, sy = int(sp[0]), int(sp[1])
        dist = float(np.linalg.norm(np.array(target) - self.player.eye))
        pulse = int(round(math.sin(self.time * 8.0) * 3.0))
        r = 22 + pulse
        arm = 9
        for dx in (-1, 1):
            for dy in (-1, 1):
                cx_, cy_ = sx + dx * r, sy + dy * r
                pygame.draw.line(self.hud, (0, 0, 0, 180), (cx_, cy_), (cx_ - dx * arm, cy_), 5)
                pygame.draw.line(self.hud, (0, 0, 0, 180), (cx_, cy_), (cx_, cy_ - dy * arm), 5)
                pygame.draw.line(self.hud, YELLOW, (cx_, cy_), (cx_ - dx * arm, cy_), 3)
                pygame.draw.line(self.hud, YELLOW, (cx_, cy_), (cx_, cy_ - dy * arm), 3)
        pts = [(sx, sy - 5), (sx + 5, sy), (sx, sy + 5), (sx - 5, sy)]
        pygame.draw.polygon(self.hud, YELLOW, pts, 2)
        self.text(f"{dist:.0f}m", self.font_small, YELLOW, (sx, sy - r - 20), "midtop")
        self.text(f"[{self.input.prompt('grapple')}]", self.font_small, YELLOW, (sx, sy + r + 6), "midtop")

    def draw_hud(self, inp, grapple_target=None):
        h = self.hud
        h.fill((0, 0, 0, 0))
        p = self.player
        cx, cy = WIDTH // 2, HEIGHT // 2

        speed = float(np.linalg.norm(p.vel))
        self._draw_speedlines(speed)

        # Sensory Boost cyber-cyan vignette frame
        if p.slowmo_active:
            pygame.draw.rect(h, (20, 220, 255, 70), (0, 0, WIDTH, HEIGHT), 14)
            self.text("SENSORY BOOST", self.font_small, CYAN, (cx, cy + 44), "midtop")

        # Speed meter + Deaths/Kills (top-left)
        pygame.draw.rect(h, (8, 12, 22, 160), (20, 20, 286, 102), border_radius=6)
        pygame.draw.rect(h, CYAN, (20, 20, 4, 102), border_radius=2)
        self.text(f"{speed:5.1f} m/s", self.font_mid, WHITE, (34, 26))
        self.text(f"PEAK {self.peak_speed:5.1f}", self.font_small, (185, 200, 215), (34, 55))
        frac = min(1.0, speed / 26.0)
        pygame.draw.rect(h, (40, 48, 62, 210), (34, 78, 256, 6))
        bar_col = CYAN if p.dash_timer > 0 else (RED if speed > 15 else WHITE)
        pygame.draw.rect(h, bar_col, (34, 78, int(256 * frac), 6))
        total_e = len(p.enemies)
        alive_e = sum(1 for e in p.enemies if e.alive)
        self.text(f"KILLS {total_e - alive_e}/{total_e}   DEATHS {self.deaths}",
                  self.font_small, (215, 225, 235), (34, 94))

        # Timer + Best time (top-centre)
        best = self.best.get(self.level.name)
        self.text(fmt_time(self.elapsed), self.font_big, WHITE, (cx, 16), "midtop")
        self.text(f"BEST {fmt_time(best)}", self.font_small, (190, 210, 225), (cx, 62), "midtop")
        if self.combo >= 1:
            ranks = [(1, "C", WHITE), (2, "B", CYAN), (3, "A", GREEN), (4, "S", YELLOW), (6, "SS", (255, 130, 40)), (8, "GHOST", RED)]
            r_lbl, r_col = "D", DIM
            for thr, rl, rc in ranks:
                if self.combo >= thr:
                    r_lbl, r_col = rl, rc
            self.text(f"RANK {r_lbl}   //   COMBO x{self.combo}", self.font_mid, r_col, (cx, 84), "midtop")

        # Level name & Tempest Focus bar (top-right)
        self.text(self.level.name, self.font_mid, WHITE, (WIDTH - 24, 22), "topright")
        self.text(self.level.subtitle, self.font_small, (185, 210, 225), (WIDTH - 24, 52), "topright")
        fx, fy, fw = WIDTH - 234, 80, 210
        pygame.draw.rect(h, (8, 12, 22, 160), (fx - 8, fy - 4, fw + 16, 36), border_radius=5)
        pygame.draw.rect(h, (40, 48, 62, 210), (fx, fy, fw, 8), border_radius=3)
        f_ready = p.focus >= 100.0
        f_col = CYAN if f_ready else (120, 140, 165)
        pygame.draw.rect(h, f_col, (fx, fy, int(fw * (p.focus / 100.0)), 8), border_radius=3)
        f_lbl = f"TEMPEST READY [{self.input.prompt('ability')}]" if f_ready else f"FOCUS {int(p.focus)}%"
        self.text(f_lbl, self.font_small, CYAN if f_ready else (180, 195, 210), (WIDTH - 24, fy + 12), "topright")

        # Ear-Piece Comms Subtitle Bar (Robotic Handler + Gangsters)
        self._draw_comms_banner()

        # Dash / Sensory Boost charges (bottom-centre)
        for i in range(DASH_CHARGES):
            fill = max(0.0, min(1.0, p.dash_charges - i))
            x = cx - 46 + i * 52
            pygame.draw.rect(h, (8, 12, 22, 175), (x, HEIGHT - 50, 44, 10), border_radius=3)
            col = CYAN if (p.slowmo_active or fill >= 1.0) else (105, 120, 145)
            pygame.draw.rect(h, col, (x, HEIGHT - 50, int(44 * fill), 10), border_radius=3)
        # Shuriken star charges (bottom-right)
        sx_base = WIDTH - 208
        for i in range(SHURIKEN_MAX):
            ready = p.shuriken_charges >= (i + 1)
            fill = max(0.0, min(1.0, p.shuriken_charges - i))
            sx = sx_base + i * 32
            sy = HEIGHT - 46
            scol = CYAN if ready else (75, 95, 118)
            pts = [(sx, sy - 9), (sx + 3, sy - 3), (sx + 9, sy), (sx + 3, sy + 3),
                   (sx, sy + 9), (sx - 3, sy + 3), (sx - 9, sy), (sx - 3, sy - 3)]
            pygame.draw.polygon(h, scol, pts)
            if not ready and fill > 0.05:
                pygame.draw.arc(h, CYAN, (sx - 11, sy - 11, 22, 22), 0, fill * 2.0 * math.pi, 2)
        self.text(f"SHURIKEN [{self.input.prompt('shuriken')}]", self.font_small, CYAN, (WIDTH - 24, HEIGHT - 54), "topright")

        self.text(f"DASH/SLOW-MO [{self.input.prompt('dash')}]   SLASH [{self.input.prompt('slash')}]   SHURIKEN [{self.input.prompt('shuriken')}]",
                  self.font_small, (215, 225, 235), (cx, HEIGHT - 32), "midtop")

        # Dynamic Ghostrunner Crosshair
        in_slash = p.enemy_in_slash_range() is not None
        if in_slash:
            cross_col = RED
            for s in (-1, 1):
                pygame.draw.line(h, RED, (cx + s * 6, cy - 6), (cx + s * 13, cy - 13), 2)
                pygame.draw.line(h, RED, (cx + s * 6, cy + 6), (cx + s * 13, cy + 13), 2)
        elif p.state == "grapple":
            cross_col = CYAN
        elif grapple_target is not None:
            cross_col = YELLOW
        else:
            cross_col = (245, 250, 255, 220)
        pygame.draw.circle(h, (0, 0, 0, 180), (cx, cy), 4)
        pygame.draw.circle(h, cross_col, (cx, cy), 3)
        if grapple_target is not None:
            self._draw_grapple_reticle(grapple_target)

        # Move / Kill feed (bottom-left)
        for i, (label, left) in enumerate(reversed(self.feed)):
            a = max(0, min(255, int(255 * left / 0.6)))
            if "CHECKPOINT" in label:
                col = GREEN
            elif "DEFLECT" in label or "TEMPEST" in label or "SENSORY" in label or "JAMMER" in label:
                col = CYAN
            elif "ELIMINATED" in label:
                col = YELLOW
            else:
                col = RED
            surf = self.font_mid.render(label, True, col)
            surf.set_alpha(a)
            h.blit(surf, (28, HEIGHT - 76 - i * 30))

        # Tutorial prompt
        tut = self.level.tutorial
        if tut and self.step < len(tut) and self.screen == "playing":
            st = tut[self.step]
            msg = st.text.format(key=self.input.prompt(st.action) if st.action else "")
            r = self.font_mid.size(msg)
            pygame.draw.rect(h, (8, 12, 22, 180), (cx - r[0] // 2 - 18, HEIGHT - 134, r[0] + 36, 64),
                             border_radius=8)
            pygame.draw.rect(h, CYAN, (cx - r[0] // 2 - 18, HEIGHT - 134, r[0] + 36, 3))
            self.text(f"PROTOCOL {self.step + 1}/{len(tut)}", self.font_small, CYAN, (cx, HEIGHT - 126), "midtop")
            self.text(msg, self.font_mid, WHITE, (cx, HEIGHT - 104), "midtop")

        # Hit / Death flashes
        if self.hit_flash > 0:
            h.fill((40, 240, 255, int(75 * self.hit_flash / 0.24)), special_flags=0)
        if self.death_flash > 0:
            h.fill((220, 20, 35, int(150 * self.death_flash / 0.52)), special_flags=0)

        # Overlays (Paused / Settings-from-Pause / Finished)
        if self.screen == "paused":
            h.fill((6, 10, 18, 180))
            self.text("PAUSED", self.font_big, CYAN, (cx, 155), "midtop")
            items = ["RESUME", "SETTINGS", "RESTART SECTOR", "MAIN MENU", "QUIT"]
            rects = self._menu_rects(len(items), top_y=250, w=380, h=50, gap=12)
            for i, (lbl, r) in enumerate(zip(items, rects)):
                self._draw_button(r, lbl, i == self.pause_idx, accent=RED if lbl == "QUIT" else CYAN)
            ctrl = (f"SLASH [{self.input.prompt('slash')}]  |  DASH/SLOW-MO [{self.input.prompt('dash')}]  |  "
                    f"GRAPPLE [{self.input.prompt('grapple')}]  |  TEMPEST [{self.input.prompt('ability')}]")
            self.text(ctrl, self.font_small, DIM, (cx, HEIGHT - 56), "midtop")
        elif self.screen == "settings":
            self._draw_settings_menu()
        elif self.screen == "finished":
            h.fill((6, 10, 18, 185))
            self.text("SECTOR CLEARED", self.font_big, CYAN, (cx, 130), "midtop")
            stats = [
                f"TIME    {fmt_time(self.elapsed)}",
                f"BEST    {fmt_time(self.best.get(self.level.name))}",
                f"KILLS   {self.kills}   |   DEATHS  {self.deaths}",
            ]
            if self.new_best:
                stats.append("NEW BEST TIME!")
            for i, line in enumerate(stats):
                self.text(line, self.font_mid, GREEN if "NEW BEST" in line else WHITE,
                          (cx, 220 + i * 38), "midtop")
            items = [
                "NEXT SECTOR" if self.level_index + 1 < len(LEVELS) else "REPLAY FROM SECTOR 1",
                "RETRY SECTOR",
                "MAIN MENU",
            ]
            rects = self._menu_rects(len(items), top_y=420, w=380, h=50, gap=12)
            for i, (lbl, r) in enumerate(zip(items, rects)):
                self._draw_button(r, lbl, i == self.finish_idx)
        elif not self.input.mouse_captured and inp.device == "kbm" and self.screen == "playing":
            self.text("Click to capture mouse & unsheathe katana", self.font_mid, CYAN, (cx, cy + 44), "midtop")


if __name__ == "__main__":
    Game().run()
