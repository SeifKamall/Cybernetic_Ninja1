"""JARVIS-Style AI Handler & Realistic Human Gangster Voice Engine.

Features:
- Loads 55 studio-quality neural-voiced WAV clips directly from `voice_pack.zip`
  (smooth British-butler JARVIS-style AI handler + realistic aggressive human
  street gangsters in both unfiltered and clean/filtered packs).
- Strict ZERO-OVERLAP playback architecture:
  * Single unified speech bus (`Channel 1`) with active-playback tracking and a
    clean 1-slot pending queue with breathing gap, so JARVIS never talks over
    himself and gangsters never mash over JARVIS!
  * Priority alerts ("WATCH OUT!", tutorial instructions, sector clear) cleanly
    stop the previous clip before starting so voices never stack.
- Graceful OS-TTS fallback if `voice_pack.zip` is absent.
- Live Profanity Filter toggle & real-time Voice Volume control.
"""
import hashlib
import io
import os
import queue
import random
import subprocess
import sys
import tempfile
import threading
import wave
import zipfile
from pathlib import Path

import numpy as np
import pygame

PACK_ZIP = Path(__file__).with_name("voice_pack.zip")

# --------------------------------------------------------------------------
# Voice Clip Catalogs: (clip_id, subtitle_text)
# --------------------------------------------------------------------------
TUTORIAL_CLIPS = {
    "look":     ("tut_look",    "Neural link online. Move your mouse to look around, sir."),
    "move":     ("tut_move",    "Use WASD to sprint forward down the rooftop."),
    "jump":     ("tut_jump",    "Press Space to leap across the gap."),
    "slide":    ("tut_slide",   "Hold Ctrl or C while sprinting to slide cleanly beneath the barrier."),
    "dash":     ("tut_dash",    "Tap Shift or Q to dash, or hold mid-air to engage Sensory Boost."),
    "wallrun":  ("tut_wallrun", "Jump onto the holographic blue billboard to wallrun, then press Space to walljump off."),
    "walljump": ("tut_wallrun", "Jump onto the holographic blue billboard to wallrun, then press Space to walljump off."),
    "grapple":  ("tut_grapple", "Aim at the yellow Gap Jammer anchor and press E or Right Mouse to grapple across."),
    "slash":    ("tut_slash",   "Gangster ahead. Press Left Mouse to slice him, or time your swing to deflect his bullets."),
    "kill":     ("tut_slash",   "Gangster ahead. Press Left Mouse to slice him, or time your swing to deflect his bullets."),
    "tempest":  ("tut_tempest", "Your Focus gauge is full. Press F or Middle Mouse to unleash a Tempest shockwave."),
    "finish":   ("tut_finish",  "Step onto the glowing emerald uplink pad ahead to complete this sector."),
}

JARVIS_COMPLIMENTS = [
    ("comp_01", "You were born for this, sir."),
    ("comp_02", "That's how you do it. Immaculate form."),
    ("comp_03", "Clean cut. Not a single wasted motion."),
    ("comp_04", "Pure precision, Runner. Your cybernetics are operating at peak efficiency."),
    ("comp_05", "Unstoppable momentum. Even I am impressed."),
    ("comp_06", "Another hostile neutralized. At this rate we will be finished before tea."),
]

JARVIS_DEFLECT = [
    ("defl_01", "Flawless deflection. Returned straight to sender."),
    ("defl_02", "Remarkable reflexes, sir. I barely had time to calculate that trajectory."),
]

JARVIS_WARNINGS = [
    ("warn_01", "WATCH OUT! Incoming fire!"),
    ("warn_02", "WATCH OUT! Hostile locked on — deflect or dodge!"),
    ("warn_03", "Incoming plasma round! Move, sir!"),
]

JARVIS_CHECKPOINT = [
    ("cp_01", "Checkpoint synchronized. Do try to keep the suit in one piece."),
    ("cp_02", "Progress locked in. Press forward, Runner."),
]

JARVIS_START = [
    ("start_01", "Neural link online. Shall we show them what you're capable of?"),
    ("start_02", "All systems nominal. Stay sharp out there."),
]

JARVIS_CLEAR = [
    ("clear_01", "Sector cleared. Honestly, you make it look far too easy."),
    ("clear_02", "Target reached. You truly were born for this."),
]

JARVIS_RESPAWN = [
    ("respawn_01", "Back online, sir. Let us pretend that last attempt never happened."),
]

JARVIS_FOCUS = [
    ("focus_01", "Tempest charge at one hundred percent. Whenever you're ready."),
]

# Human-voiced street gangsters: (raw_id, raw_text, clean_id, clean_text)
GANGSTER_SPOT = [
    ("graw_spot_01", "What the hell?! Get that damn cyborg!",
     "gcln_spot_01", "What the—?! Get that cyber-freak!"),
    ("graw_spot_02", "Oh shit, it's a ninja! Light him up!",
     "gcln_spot_02", "Whoa, it's a runner! Light him up!"),
    ("graw_spot_03", "Waste this bastard before he gets close!",
     "gcln_spot_03", "Drop this punk before he gets close!"),
    ("graw_spot_04", "Who the fuck is this guy?! Shoot him!",
     "gcln_spot_04", "Who the heck is this guy?! Shoot him!"),
    ("graw_spot_05", "Don't just stand there, blast his ass!",
     "gcln_spot_05", "Don't just stand there, take him down!"),
]

GANGSTER_SHOOT = [
    ("graw_shoot_01", "Eat lead, asshole!",         "gcln_shoot_01", "Eat lead, tin-can!"),
    ("graw_shoot_02", "Hold still, you damn freak!", "gcln_shoot_02", "Hold still, you cyber-punk!"),
    ("graw_shoot_03", "Die already, bastard!",       "gcln_shoot_03", "Stay down already, punk!"),
    ("graw_shoot_04", "Try dodging this shit!",      "gcln_shoot_04", "Try dodging this!"),
    ("graw_shoot_05", "I'll blow your damn head off!", "gcln_shoot_05", "I'm taking you offline!"),
]

GANGSTER_PANIC = [
    ("graw_panic_01", "Damn it, he sliced him in half!", "gcln_panic_01", "No way, he took him out!"),
    ("graw_panic_02", "Oh shit, he's right on top of us!", "gcln_panic_02", "Watch it, he's right on top of us!"),
    ("graw_panic_03", "Fuck, he deflected my shot!",     "gcln_panic_03", "No way, he deflected my shot!"),
]



GANGSTER_TAUNT = [
    ("graw_taunt_01", "Flank that bastard! Cut him off!",
     "gcln_taunt_01", "Flank that runner! Cut him off!"),
    ("graw_taunt_02", "Move in, move in! Don't let the freak escape!",
     "gcln_taunt_02", "Move in, move in! Don't let the freak escape!"),
    ("graw_taunt_03", "I got eyes on the cyber-rat! Open fire!",
     "gcln_taunt_03", "I got eyes on the cyber-rat! Open fire!"),
    ("graw_taunt_04", "You're dead meat, ninja!",
     "gcln_taunt_04", "You're dead meat, ninja!"),
    ("graw_taunt_05", "Keep shooting, dammit! Pin him down!",
     "gcln_taunt_05", "Keep shooting, come on! Pin him down!"),
    ("graw_taunt_06", "Where the hell did he go?! Watch the walls!",
     "gcln_taunt_06", "Where on earth did he go?! Watch the walls!"),
    ("graw_taunt_07", "He's sliding right at us! Blast him!",
     "gcln_taunt_07", "He's sliding right at us! Blast him!"),
    ("graw_taunt_08", "Reloading! Cover my ass!",
     "gcln_taunt_08", "Reloading! Cover me!"),
    ("graw_taunt_09", "Shit, he's too fast! Spread out!",
     "gcln_taunt_09", "No way, he's too fast! Spread out!"),
    ("graw_taunt_10", "Come here you little bastard, I'll scrap you!",
     "gcln_taunt_10", "Come here you little punk, I'll scrap you!"),
    ("graw_taunt_11", "Take this, you chrome-plated asshole!",
     "gcln_taunt_11", "Take this, you chrome-plated tin-can!"),
    ("graw_taunt_12", "Watch the rooftops, he's jumping!",
     "gcln_taunt_12", "Watch the rooftops, he's jumping!"),
]


def _wav_bytes_to_sound(wav_bytes: bytes, style: str):
    """Decode WAV bytes cleanly, apply subtle studio polish, and return (Sound, duration)."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if sw != 2 or not raw:
            return None, 0.0
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
        if n_ch > 1:
            arr = arr.reshape(-1, n_ch).mean(axis=1)
        dur = len(arr) / max(sr, 1)

        # Gentle studio normalization (NO harsh metallic distortion!)
        peak = float(np.max(np.abs(arr))) if len(arr) else 1.0
        if peak > 1e-4:
            arr = arr / peak * (0.86 if style == "robot" else 0.90)

        if style == "robot":
            # Ultra-subtle JARVIS earpiece air/presence sheen (crystal-clear human-like AI)
            delay = max(1, int(sr * 0.0045))
            if len(arr) > delay:
                arr = arr.copy()
                arr[delay:] += arr[:-delay] * 0.08
            arr = np.clip(arr, -1.0, 1.0)

        init = pygame.mixer.get_init()
        target_sr = init[0] if init else 44100
        if sr != target_sr and len(arr) > 1:
            new_len = int(round(len(arr) * target_sr / sr))
            x_old = np.linspace(0.0, 1.0, len(arr))
            x_new = np.linspace(0.0, 1.0, new_len)
            arr = np.interp(x_new, x_old, arr)

        pcm = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
        stereo = np.column_stack((pcm, pcm))
        return pygame.sndarray.make_sound(stereo), dur
    except Exception:
        return None, 0.0


def _synth_wav_os_fallback(text: str, wav_path: str) -> bool:
    """Graceful fallback to built-in OS TTS only if voice_pack.zip is missing."""
    try:
        if sys.platform == "win32":
            safe = text.replace("'", "''").replace('"', "")
            ps = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                "$s.Rate = 1; "
                f"$s.SetOutputToWaveFile('{wav_path}'); "
                f"$s.Speak('{safe}'); "
                "$s.Dispose();"
            )
            r = subprocess.run(
                ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps],
                capture_output=True, timeout=6,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            return r.returncode == 0 and os.path.exists(wav_path) and os.path.getsize(wav_path) > 200
        elif sys.platform == "darwin":
            aiff = wav_path + ".aiff"
            r = subprocess.run(["say", "-v", "Daniel", "-o", aiff, text], capture_output=True, timeout=6)
            if r.returncode != 0:
                r = subprocess.run(["say", "-o", aiff, text], capture_output=True, timeout=6)
            if r.returncode == 0 and os.path.exists(aiff):
                r2 = subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@22050", aiff, wav_path],
                                    capture_output=True, timeout=6)
                try:
                    os.remove(aiff)
                except OSError:
                    pass
                return r2.returncode == 0 and os.path.exists(wav_path)
    except Exception:
        return False
    return False


class VoiceEngine:
    """Non-overlapping studio voice engine for JARVIS AI Handler & Human Gangsters."""

    def __init__(self, voice_vol: float = 0.85, profanity_filter: bool = False):
        self.voice_vol = voice_vol
        self.profanity_filter = profanity_filter
        self.enabled = bool(pygame.mixer.get_init())
        self.clips = {}          # clip_id -> (pygame.Sound, duration_s)
        self.pack_loaded_count = 0
        self.pack_source = "MISSING" 
        self.fallback_cache = {}
        self.cache_dir = Path(tempfile.gettempdir()) / "ghostrunner_voice_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Live HUD subtitle state
        self.subtitle_speaker = ""
        self.subtitle_text = ""
        self.subtitle_style = "robot"
        self.subtitle_timer = 0.0

        # Strict non-overlap speech bus state
        self._channel = None
        self._busy_timer = 0.0
        self._gap_timer = 0.0
        self._pending = None     # Optional (clip_id, text, style, speaker) queued cleanly behind active line

        # Per-category cooldowns so dialogue feels natural and cinematic
        self._handler_cd = 0.0
        self._warn_cd = 0.0
        self._gangster_cd = 0.0
        self._respawn_cd = 0.0
        self._rng = random.Random(42)

        if self.enabled:
            try:
                self._channel = pygame.mixer.Channel(1)
            except Exception:
                self._channel = None
            self._load_voice_pack()

        # Background OS-TTS fallback queue (only used if voice_pack.zip is absent)
        self._q = queue.Queue(maxsize=4)
        self._worker = threading.Thread(target=self._run_fallback_worker, daemon=True)
        self._worker.start()

    def _find_voice_pack_zip(self):
        """Auto-discover voice_pack.zip even if renamed by browser (e.g. voice_pack (1).zip)."""
        here = Path(__file__).resolve().parent
        cwd = Path.cwd().resolve()
        search_dirs = [here]
        if cwd != here:
            search_dirs.append(cwd)
        if here.parent not in search_dirs:
            search_dirs.append(here.parent)

        candidates = []
        for d in search_dirs:
            if not d.exists():
                continue
            exact = d / "voice_pack.zip"
            if exact.is_file():
                candidates.append(exact)
            for p in d.glob("voice_pack*.zip"):
                if p.is_file() and p not in candidates:
                    candidates.append(p)
        if not candidates:
            return None
        # Prefer the archive with the most WAV clips (then newest mtime)
        best = None
        best_score = (-1, -1.0)
        for p in candidates:
            try:
                with zipfile.ZipFile(p, "r") as zf:
                    n_wav = sum(1 for n in zf.namelist() if n.lower().endswith(".wav"))
                score = (n_wav, p.stat().st_mtime)
                if score > best_score and n_wav > 0:
                    best_score = score
                    best = p
            except Exception:
                continue
        return best

    def _load_voice_pack(self):
        """Load all pre-rendered studio WAVs from voice_pack.zip or extracted folder."""
        # 1. Try zip archive (handles voice_pack.zip, voice_pack (1).zip, etc.)
        zp = self._find_voice_pack_zip()
        if zp is not None:
            try:
                with zipfile.ZipFile(zp, "r") as zf:
                    for name in zf.namelist():
                        if not name.lower().endswith(".wav"):
                            continue
                        cid = Path(name).stem
                        style = "gangster" if cid.startswith(("graw_", "gcln_")) else "robot"
                        snd, dur = _wav_bytes_to_sound(zf.read(name), style)
                        if snd is not None:
                            self.clips[cid] = (snd, dur)
                if self.clips:
                    self.pack_loaded_count = len(self.clips)
                    self.pack_source = zp.name
                    return
            except Exception:
                pass

        # 2. Fallback: check extracted voice_pack/ folder or loose .wav files
        here = Path(__file__).resolve().parent
        for folder in (here / "voice_pack", Path.cwd() / "voice_pack", here):
            if not folder.is_dir():
                continue
            wavs = list(folder.glob("*.wav"))
            if not wavs:
                continue
            loaded = 0
            for wp in wavs:
                cid = wp.stem
                if not cid.startswith(("tut_", "comp_", "defl_", "warn_", "cp_", "start_",
                                       "clear_", "respawn_", "focus_", "graw_", "gcln_")):
                    continue
                style = "gangster" if cid.startswith(("graw_", "gcln_")) else "robot"
                try:
                    snd, dur = _wav_bytes_to_sound(wp.read_bytes(), style)
                    if snd is not None:
                        self.clips[cid] = (snd, dur)
                        loaded += 1
                except Exception:
                    continue
            if loaded > 0:
                self.pack_loaded_count = len(self.clips)
                self.pack_source = folder.name + "/"
                return

    def set_volume(self, vol: float):
        self.voice_vol = max(0.0, min(1.0, float(vol)))
        if self._channel is not None:
            try:
                self._channel.set_volume(self.voice_vol)
            except Exception:
                pass

    def set_profanity_filter(self, on: bool):
        self.profanity_filter = bool(on)

    def is_speaking(self) -> bool:
        if self._busy_timer > 0.0:
            return True
        if self._channel is not None:
            try:
                return bool(self._channel.get_busy())
            except Exception:
                return False
        return False

    def tick(self, dt: float):
        self.subtitle_timer = max(0.0, self.subtitle_timer - dt)
        self._busy_timer = max(0.0, self._busy_timer - dt)
        self._handler_cd = max(0.0, self._handler_cd - dt)
        self._warn_cd = max(0.0, self._warn_cd - dt)
        self._gangster_cd = max(0.0, self._gangster_cd - dt)
        self._respawn_cd = max(0.0, self._respawn_cd - dt)

        # Play queued line strictly AFTER current voice finishes + natural 0.25s pause
        if self._pending is not None:
            if not self.is_speaking():
                self._gap_timer -= dt
                if self._gap_timer <= 0.0:
                    cid, text, style, speaker = self._pending
                    self._pending = None
                    self._play_now(cid, text, style, speaker)

    def _play_now(self, clip_id: str, text: str, style: str, speaker: str):
        self.subtitle_style = style
        self.subtitle_speaker = speaker
        self.subtitle_text = text

        if not self.enabled or self.voice_vol <= 0.01 or self._channel is None:
            self.subtitle_timer = max(2.2, min(4.8, 1.4 + len(text) * 0.045))
            return

        if clip_id and clip_id in self.clips:
            snd, dur = self.clips[clip_id]
            try:
                self._channel.stop()
                self._channel.set_volume(self.voice_vol * 0.96)
                self._channel.play(snd)
                self._busy_timer = dur + 0.12
                self.subtitle_timer = max(2.0, dur + 0.55)
                return
            except Exception:
                pass

        # Fallback if clip not in voice_pack.zip
        self.subtitle_timer = max(2.2, min(4.5, 1.4 + len(text) * 0.045))
        key = (style, text)
        if key in self.fallback_cache:
            snd, dur = self.fallback_cache[key]
            try:
                self._channel.stop()
                self._channel.set_volume(self.voice_vol * 0.90)
                self._channel.play(snd)
                self._busy_timer = dur + 0.12
            except Exception:
                pass
            return
        try:
            self._q.put_nowait((style, text))
        except queue.Full:
            pass

    def speak(self, text: str, style: str = "robot", speaker: str = None,
              priority: bool = False, clip_id: str = None):
        """Play a voice line with ZERO overlapping speech."""
        if not text:
            return
        spk = speaker or ("JARVIS // AI" if style == "robot" else "CYBER-GANGSTER")

        if self.is_speaking():
            if priority:
                # Cleanly stop previous line before starting urgent alert or new tutorial step
                self._pending = None
                if self._channel is not None:
                    try:
                        self._channel.stop()
                    except Exception:
                        pass
                self._busy_timer = 0.0
                self._play_now(clip_id, text, style, spk)
            else:
                # Never overlap! Queue at most 1 follow-up AI remark cleanly after current line ends
                if style == "robot" and self._pending is None:
                    self._pending = (clip_id, text, style, spk)
                    self._gap_timer = 0.25
            return

        self._play_now(clip_id, text, style, spk)

    def _run_fallback_worker(self):
        while True:
            style, text = self._q.get()
            key = (style, text)
            if key in self.fallback_cache:
                continue
            h = hashlib.md5(f"{style}:{text}".encode("utf-8")).hexdigest()[:12]
            wav_path = str(self.cache_dir / f"fb_{style}_{h}.wav")
            if not (os.path.exists(wav_path) and os.path.getsize(wav_path) > 200):
                ok = _synth_wav_os_fallback(text, wav_path)
            else:
                ok = True
            if ok:
                try:
                    snd, dur = _wav_bytes_to_sound(Path(wav_path).read_bytes(), style)
                    if snd is not None:
                        self.fallback_cache[key] = (snd, dur)
                        if not self.is_speaking() and self._channel is not None and self.voice_vol > 0.01:
                            self._channel.set_volume(self.voice_vol * 0.90)
                            self._channel.play(snd)
                            self._busy_timer = dur + 0.12
                except Exception:
                    pass

    # -- High-level game triggers ------------------------------------------
    def say_tutorial(self, text: str, event_key: str = ""):
        base_key = event_key.split("|")[0] if event_key else ""
        if base_key in TUTORIAL_CLIPS:
            cid, spoken_txt = TUTORIAL_CLIPS[base_key]
            self.speak(spoken_txt, style="robot", speaker="JARVIS // PROTOCOL", priority=True, clip_id=cid)
        else:
            self.speak(text, style="robot", speaker="JARVIS // PROTOCOL", priority=True)

    def say_compliment(self, kind: str = "kill"):
        if self._handler_cd > 0:
            return
        pool = JARVIS_DEFLECT if kind == "deflect" else JARVIS_COMPLIMENTS
        cid, txt = self._rng.choice(pool)
        self.speak(txt, style="robot", speaker="JARVIS // AI", clip_id=cid)
        self._handler_cd = 4.2

    def say_warning(self):
        if self._warn_cd > 0:
            return
        cid, txt = self._rng.choice(JARVIS_WARNINGS)
        self.speak(txt, style="robot", speaker="JARVIS // ALERT", priority=True, clip_id=cid)
        self._warn_cd = 4.8

    def say_checkpoint(self):
        if self._handler_cd > 0:
            return
        cid, txt = self._rng.choice(JARVIS_CHECKPOINT)
        self.speak(txt, style="robot", speaker="JARVIS // AI", clip_id=cid)
        self._handler_cd = 3.5

    def say_start(self):
        cid, txt = self._rng.choice(JARVIS_START)
        self.speak(txt, style="robot", speaker="JARVIS // AI", priority=True, clip_id=cid)
        self._handler_cd = 3.0

    def say_clear(self):
        cid, txt = self._rng.choice(JARVIS_CLEAR)
        self.speak(txt, style="robot", speaker="JARVIS // AI", priority=True, clip_id=cid)

    def say_respawn(self):
        if self._respawn_cd > 0:
            return
        cid, txt = self._rng.choice(JARVIS_RESPAWN)
        self.speak(txt, style="robot", speaker="JARVIS // AI", priority=True, clip_id=cid)
        self._respawn_cd = 10.0

    def say_focus_ready(self):
        if self._handler_cd > 0:
            return
        cid, txt = self._rng.choice(JARVIS_FOCUS)
        self.speak(txt, style="robot", speaker="JARVIS // AI", clip_id=cid)
        self._handler_cd = 5.0

    def say_gangster(self, situation: str = "shoot"):
        if self._gangster_cd > 0 or self.is_speaking():
            return
        pool = (GANGSTER_SPOT if situation == "spot" else
                GANGSTER_PANIC if situation == "panic" else
                GANGSTER_TAUNT if situation == "taunt" else
                GANGSTER_SHOOT + GANGSTER_TAUNT[:6])
        raw_id, raw_txt, cln_id, cln_txt = self._rng.choice(pool)
        if self.profanity_filter:
            self.speak(cln_txt, style="gangster", speaker="CYBER-GANGSTER", clip_id=cln_id)
        else:
            self.speak(raw_txt, style="gangster", speaker="CYBER-GANGSTER", clip_id=raw_id)
        self._gangster_cd = 2.0