"""Procedural cyberpunk sound effects & 128 BPM darksynth action soundtrack.

Generates all SFX and a seamless looping action soundtrack in memory using NumPy
and plays them via pygame.mixer with independent Soundtrack and Main SFX/VFX
volume controls. Fails gracefully if no audio device is present.
"""
from pathlib import Path
import math
import numpy as np
import pygame

SAMPLE_RATE = 44100


def _to_sound(wave: np.ndarray, base_gain: float = 0.5):
    wave = np.clip(wave * base_gain, -1.0, 1.0)
    pcm = (wave * 32767.0).astype(np.int16)
    stereo = np.column_stack((pcm, pcm))
    return pygame.sndarray.make_sound(stereo)


def _noise(n: int, rng):
    return rng.uniform(-1.0, 1.0, n)


def _lowpass(x: np.ndarray, alpha: float) -> np.ndarray:
    k_len = max(3, int(round(1.0 / max(alpha, 0.02))) * 2)
    t = np.arange(k_len, dtype=np.float64)
    kernel = np.exp(-t * alpha)
    kernel /= kernel.sum()
    return np.convolve(x, kernel, mode="same")


def _saw(phase: np.ndarray) -> np.ndarray:
    return 2.0 * (phase / (2.0 * np.pi) - np.floor(0.5 + phase / (2.0 * np.pi)))


class SoundBank:
    def __init__(self, music_vol: float = 0.55, sfx_vol: float = 0.75):
        self.enabled = False
        self.sounds = {}
        self.base_gains = {}
        self.music_vol = music_vol
        self.sfx_vol = sfx_vol
        self.music_sound = None
        self.music_slowmo_sound = None
        self.rain_sound = None
        self.music_channel = None
        self.music_slowmo_channel = None
        self.rain_channel = None
        self.slowmo_mix = 0.0
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=SAMPLE_RATE, size=-16, channels=2, buffer=512)
            pygame.mixer.set_num_channels(20)
            self._build_sfx()
            self._load_external_sfx()
            self._build_rain_ambience()
            self._build_soundtrack()
            self.enabled = True
            self.set_sfx_volume(self.sfx_vol)
            self.start_music()
        except Exception:
            self.enabled = False

    def set_sfx_volume(self, vol: float):
        self.sfx_vol = max(0.0, min(1.0, float(vol)))
        if not self.enabled:
            return
        for name, snd in self.sounds.items():
            snd.set_volume(self.base_gains.get(name, 0.5) * self.sfx_vol)

    def _apply_music_mix(self):
        if not self.enabled:
            return
        base_v = self.music_vol * 0.65
        m = max(0.0, min(1.0, self.slowmo_mix))
        if self.music_channel is not None:
            self.music_channel.set_volume(base_v * (1.0 - m * 0.82))
        if self.music_slowmo_channel is not None:
            self.music_slowmo_channel.set_volume(base_v * (m * 0.88))
        if self.rain_channel is not None:
            self.rain_channel.set_volume(self.sfx_vol * 0.16 * (1.0 - m * 0.45))

    def set_slowmo_mix(self, blend: float):
        self.slowmo_mix = max(0.0, min(1.0, float(blend)))
        self._apply_music_mix()

    def set_music_volume(self, vol: float):
        self.music_vol = max(0.0, min(1.0, float(vol)))
        self._apply_music_mix()

    def start_music(self):
        if not self.enabled or self.music_sound is None:
            return
        try:
            self.music_channel = pygame.mixer.Channel(0)
            self.music_channel.play(self.music_sound, loops=-1)
            if self.music_slowmo_sound is not None:
                self.music_slowmo_channel = pygame.mixer.Channel(3)
                self.music_slowmo_channel.play(self.music_slowmo_sound, loops=-1)
            if self.rain_sound is not None:
                self.rain_channel = pygame.mixer.Channel(4)
                self.rain_channel.play(self.rain_sound, loops=-1)
            self._apply_music_mix()
        except Exception:
            pass

    def play_3d(self, name: str, listener_pos, listener_right, source_pos, max_dist: float = 42.0):
        if not (self.enabled and name in self.sounds and self.sfx_vol > 0.001):
            return
        try:
            rel = np.asarray(source_pos, dtype=np.float32) - np.asarray(listener_pos, dtype=np.float32)
            dist = float(np.linalg.norm(rel))
            if dist >= max_dist:
                return
            atten = max(0.08, 1.0 - (dist / max_dist) ** 1.35)
            pan = 0.0 if dist < 1e-4 else float(np.clip(np.dot(rel / dist, listener_right), -1.0, 1.0))
            gain = self.base_gains.get(name, 0.5) * self.sfx_vol * atten
            left = gain * math.sqrt(0.5 * (1.0 - pan))
            right = gain * math.sqrt(0.5 * (1.0 + pan))
            ch = pygame.mixer.find_channel(True)
            if ch is not None:
                ch.set_volume(left, right)
                ch.play(self.sounds[name])
        except Exception:
            pass

    def _load_external_sfx(self):
        sfx_dir = Path(__file__).parent / "assets" / "sfx"
        if not sfx_dir.is_dir():
            return
        for ext in ("*.wav", "*.ogg"):
            for fp in sfx_dir.glob(ext):
                try:
                    self.sounds[fp.stem] = pygame.mixer.Sound(str(fp))
                    self.base_gains.setdefault(fp.stem, 0.72)
                except Exception:
                    pass

    def _build_rain_ambience(self):
        rng = np.random.default_rng(777)
        n = int(SAMPLE_RATE * 3.0)
        raw = _noise(n, rng)
        rain = _lowpass(raw, 0.08) * 0.55 + (raw - _lowpass(raw, 0.35)) * 0.18
        fade = int(SAMPLE_RATE * 0.15)
        rain[:fade] = rain[:fade] * np.linspace(0, 1, fade) + rain[-fade:] * np.linspace(1, 0, fade)
        self.rain_sound = _to_sound(rain, 0.55)

    def play(self, name: str):
        if self.enabled and name in self.sounds and self.sfx_vol > 0.001:
            try:
                # Reserve channels 0 (music) and 1-2 (voices)
                ch = pygame.mixer.find_channel(True)
                if ch is not None:
                    ch.set_volume(self.base_gains.get(name, 0.5) * self.sfx_vol)
                    ch.play(self.sounds[name])
            except Exception:
                pass

    def _add(self, name: str, wave: np.ndarray, gain: float):
        self.sounds[name] = _to_sound(wave, 1.0)
        self.base_gains[name] = gain

    def _build_sfx(self):
        rng = np.random.default_rng(2077)

        # 1. Katana slash
        t = np.linspace(0, 0.19, int(SAMPLE_RATE * 0.19), endpoint=False)
        env = np.exp(-t * 18.0) * np.minimum(1.0, t / 0.012)
        whoosh = _lowpass(_noise(len(t), rng), 0.18) * np.exp(-t * 14.0)
        freq = 1600.0 * np.exp(-t * 10.0) + 280.0
        phase = 2.0 * np.pi * np.cumsum(freq) / SAMPLE_RATE
        blade = np.sin(phase) * 0.45 + np.sin(phase * 2.3) * 0.2
        self._add("slash", (whoosh * 0.8 + blade * 0.6) * env, 0.52)

        # 2. Enemy kill / cyber slice
        t = np.linspace(0, 0.28, int(SAMPLE_RATE * 0.28), endpoint=False)
        sub = np.sin(2.0 * np.pi * (130.0 * np.exp(-t * 12.0) + 42.0) * t) * np.exp(-t * 11.0)
        crunch = _noise(len(t), rng) * np.exp(-t * 24.0) * 0.7
        ring = np.sin(2.0 * np.pi * 2400.0 * t) * np.exp(-t * 20.0) * 0.35
        self._add("kill", sub * 0.9 + crunch + ring, 0.65)

        # 3. Bullet deflect (parry clang)
        t = np.linspace(0, 0.36, int(SAMPLE_RATE * 0.36), endpoint=False)
        clang = (np.sin(2 * np.pi * 1980 * t) * 0.45 +
                 np.sin(2 * np.pi * 3120 * t) * 0.35 +
                 np.sin(2 * np.pi * 4680 * t) * 0.25) * np.exp(-t * 11.0)
        spark = _noise(len(t), rng) * np.exp(-t * 45.0) * 0.6
        self._add("deflect", clang + spark, 0.65)

        # 4. Dash
        t = np.linspace(0, 0.22, int(SAMPLE_RATE * 0.22), endpoint=False)
        n_burst = _lowpass(_noise(len(t), rng), 0.10) * np.exp(-t * 15.0)
        sweep = np.sin(2 * np.pi * np.cumsum(520.0 * np.exp(-t * 14.0) + 90.0) / SAMPLE_RATE) * np.exp(-t * 16.0)
        self._add("dash", n_burst * 0.8 + sweep * 0.55, 0.52)

        # 5. Sensory Boost enter
        t = np.linspace(0, 0.28, int(SAMPLE_RATE * 0.28), endpoint=False)
        f_drop = 260.0 * np.exp(-t * 9.0) + 48.0
        warp = np.sin(2 * np.pi * np.cumsum(f_drop) / SAMPLE_RATE) * np.exp(-t * 7.0)
        self._add("slowmo", warp * 0.85, 0.52)

        # 6. Grapple fire & winch
        t = np.linspace(0, 0.24, int(SAMPLE_RATE * 0.24), endpoint=False)
        clack = _noise(len(t), rng) * np.exp(-t * 60.0) * 0.8
        whine = np.sin(2 * np.pi * np.cumsum(420.0 + 1800.0 * t) / SAMPLE_RATE) * np.exp(-t * 10.0) * 0.4
        self._add("grapple", clack + whine, 0.48)

        # 7. Tempest shockwave
        t = np.linspace(0, 0.48, int(SAMPLE_RATE * 0.48), endpoint=False)
        boom = np.sin(2 * np.pi * np.cumsum(210.0 * np.exp(-t * 8.0) + 36.0) / SAMPLE_RATE) * np.exp(-t * 6.0)
        blast = _lowpass(_noise(len(t), rng), 0.14) * np.exp(-t * 8.0) * 0.85
        self._add("tempest", boom * 0.9 + blast, 0.70)

        # 8. Gangster cyber-gun shot
        t = np.linspace(0, 0.16, int(SAMPLE_RATE * 0.16), endpoint=False)
        pew = np.sin(2 * np.pi * np.cumsum(1350.0 * np.exp(-t * 22.0) + 170.0) / SAMPLE_RATE) * np.exp(-t * 18.0)
        crack = _noise(len(t), rng) * np.exp(-t * 38.0) * 0.45
        self._add("shot", pew * 0.65 + crack, 0.40)

        # 9. Jump & Updraft boost pad
        t = np.linspace(0, 0.14, int(SAMPLE_RATE * 0.14), endpoint=False)
        jmp = np.sin(2 * np.pi * np.cumsum(180.0 + 700.0 * t) / SAMPLE_RATE) * np.exp(-t * 20.0)
        self._add("jump", jmp * 0.55, 0.34)

        t = np.linspace(0, 0.30, int(SAMPLE_RATE * 0.30), endpoint=False)
        pad = np.sin(2 * np.pi * np.cumsum(220.0 + 1600.0 * t) / SAMPLE_RATE) * np.exp(-t * 8.0)
        self._add("boostpad", pad * 0.65, 0.52)

        # 10. Checkpoint chime & Menu click
        t = np.linspace(0, 0.32, int(SAMPLE_RATE * 0.32), endpoint=False)
        chime = (np.sin(2 * np.pi * 660 * t) * np.exp(-t * 10.0) +
                 np.sin(2 * np.pi * 990 * np.maximum(0, t - 0.06)) * (t > 0.06) * np.exp(-(t - 0.06) * 9.0))
        self._add("checkpoint", chime * 0.55, 0.45)

        t = np.linspace(0, 0.06, int(SAMPLE_RATE * 0.06), endpoint=False)
        click = np.sin(2 * np.pi * 1150 * t) * np.exp(-t * 65.0)
        # Cyber-shuriken throw: rapid metallic spin-zing + air slice
        t = np.linspace(0, 0.22, int(SAMPLE_RATE * 0.22), endpoint=False)
        freq = 1650.0 * np.exp(-t * 6.5) + 420.0
        spin = 0.65 + 0.35 * np.sin(2 * np.pi * 48.0 * t)
        shur = (np.sin(2 * np.pi * np.cumsum(freq) / SAMPLE_RATE) * 0.55 * spin
                + _noise(len(t), rng) * 0.35) * np.exp(-t * 14.0)
        self._add("shuriken", shur, 0.52)

        # Sensory Boost deep sub-bass time-dilation pulse
        t_sm = np.linspace(0, 0.32, int(SAMPLE_RATE * 0.32), endpoint=False)
        f_sm = 140.0 * np.exp(-t_sm * 6.5) + 38.0
        sm_wave = np.sin(2 * np.pi * np.cumsum(f_sm) / SAMPLE_RATE) * np.exp(-t_sm * 5.2)
        self._add("slowmo", sm_wave * 0.65, 0.50)

        # Energy shield ricochet clang
        t_sb = np.linspace(0, 0.18, int(SAMPLE_RATE * 0.18), endpoint=False)
        sb_wave = (np.sin(2 * np.pi * 1380 * t_sb) * 0.45 +
                   np.sin(2 * np.pi * 2140 * t_sb) * 0.35 +
                   _noise(len(t_sb), rng) * 0.25) * np.exp(-t_sb * 19.0)
        self._add("shield_block", sb_wave * 0.60, 0.52)

        self._add("click", click * 0.6, 0.38)

        # 11. Death glitch buzz
        t = np.linspace(0, 0.28, int(SAMPLE_RATE * 0.28), endpoint=False)
        buzz = np.sign(np.sin(2 * np.pi * (95.0 - 45.0 * t) * t)) * np.exp(-t * 10.0) * 0.45
        static = _noise(len(t), rng) * np.exp(-t * 14.0) * 0.5
        self._add("death", buzz + static, 0.50)

        # 12. Level complete cyber chord
        t = np.linspace(0, 0.65, int(SAMPLE_RATE * 0.65), endpoint=False)
        chord = (np.sin(2 * np.pi * 523.25 * t) +
                 np.sin(2 * np.pi * 659.25 * t) +
                 np.sin(2 * np.pi * 783.99 * t) +
                 np.sin(2 * np.pi * 1046.5 * t) * 0.6) * 0.24 * np.exp(-t * 4.2)
        self._add("goal", chord, 0.55)

    def _build_soundtrack(self):
        """Synthesize a seamless 8-bar 128 BPM cyberpunk darksynth action loop."""
        bpm = 128.0
        beat_s = 60.0 / bpm
        step_s = beat_s / 4.0      # 16th-note grid
        n_bars = 8
        total_steps = n_bars * 16
        dur = total_steps * step_s
        n_samples = int(round(dur * SAMPLE_RATE))
        t = np.arange(n_samples, dtype=np.float64) / SAMPLE_RATE
        mix = np.zeros(n_samples, dtype=np.float64)
        rng = np.random.default_rng(1337)

        # Chord roots per bar (D minor / Phrygian cyberpunk progression: D, D, Bb, C, D, D, F, A)
        bar_roots = [73.42, 73.42, 58.27, 65.41, 73.42, 73.42, 87.31, 55.00]
        # Arpeggio intervals (semitones) for driving cyber-lead
        arp_pattern = [0, 12, 7, 10, 0, 12, 15, 14, 0, 12, 7, 10, 17, 15, 14, 10]

        # 1. Driving 16th-note darksynth saw bass + sidechain ducking on kick beats
        bass_freq = np.zeros(n_samples, dtype=np.float64)
        bass_env = np.zeros(n_samples, dtype=np.float64)
        arp_freq = np.zeros(n_samples, dtype=np.float64)
        arp_env = np.zeros(n_samples, dtype=np.float64)

        for s_idx in range(total_steps):
            i0 = int(round(s_idx * step_s * SAMPLE_RATE))
            i1 = min(n_samples, int(round((s_idx + 1) * step_s * SAMPLE_RATE)))
            if i1 <= i0:
                continue
            lt = np.arange(i1 - i0, dtype=np.float64) / SAMPLE_RATE
            bar = s_idx // 16
            step_in_bar = s_idx % 16
            root = bar_roots[bar]

            # Octave bounce on off-beats
            bf = root * (2.0 if (step_in_bar % 4 == 2) else 1.0)
            bass_freq[i0:i1] = bf
            # Punchy 16th envelope + kick sidechain duck on beats 0,4,8,12
            duck = 0.35 if (step_in_bar % 4 == 0) else 1.0
            bass_env[i0:i1] = duck * np.exp(-lt * 10.5) * np.minimum(1.0, lt / 0.004)

            # Cyber-lead arp (plays across bars 4-7 and half-density on bars 0-3)
            if bar >= 4 or (step_in_bar % 2 == 0):
                semi = arp_pattern[step_in_bar]
                arp_freq[i0:i1] = root * 4.0 * (2.0 ** (semi / 12.0))
                arp_env[i0:i1] = (0.28 if bar >= 4 else 0.16) * np.exp(-lt * 14.0) * np.minimum(1.0, lt / 0.005)

        bass_phase = 2.0 * np.pi * np.cumsum(bass_freq) / SAMPLE_RATE
        bass_raw = _saw(bass_phase) * 0.65 + np.sin(bass_phase) * 0.55
        bass = _lowpass(bass_raw, 0.22) * bass_env * 0.52
        mix += bass

        arp_phase = 2.0 * np.pi * np.cumsum(arp_freq) / SAMPLE_RATE
        arp_raw = (_saw(arp_phase) + _saw(arp_phase * 1.006)) * 0.5
        arp = _lowpass(arp_raw, 0.30) * arp_env * 0.55
        mix += arp

        # 2. Dark atmospheric synth pad (subtle fifth + minor third)
        pad = np.zeros(n_samples, dtype=np.float64)
        for bar, root in enumerate(bar_roots):
            i0 = int(round(bar * 16 * step_s * SAMPLE_RATE))
            i1 = min(n_samples, int(round((bar + 1) * 16 * step_s * SAMPLE_RATE)))
            lt = t[i0:i1]
            p_wave = (np.sin(2 * np.pi * root * 2.0 * lt) * 0.45 +
                      np.sin(2 * np.pi * root * 3.0 * lt) * 0.30 +
                      np.sin(2 * np.pi * root * 2.0 * (2 ** (3 / 12)) * lt) * 0.25)
            pad[i0:i1] = p_wave * 0.14
        mix += pad

        # 3. Punchy 4-on-the-floor Kick, Gated Cyber-Snare, and 16th Hi-hats
        kick_len = int(0.16 * SAMPLE_RATE)
        kt = np.arange(kick_len) / SAMPLE_RATE
        kick = np.sin(2 * np.pi * np.cumsum(155.0 * np.exp(-kt * 28.0) + 46.0) / SAMPLE_RATE) * np.exp(-kt * 16.0)

        snare_len = int(0.18 * SAMPLE_RATE)
        st = np.arange(snare_len) / SAMPLE_RATE
        snare = (_noise(snare_len, rng) * 0.65 + np.sin(2 * np.pi * 195 * st) * 0.45) * np.exp(-st * 18.0)

        hat_len = int(0.045 * SAMPLE_RATE)
        ht = np.arange(hat_len) / SAMPLE_RATE
        hat_raw = _noise(hat_len, rng)
        hat = (hat_raw - _lowpass(hat_raw, 0.35)) * np.exp(-ht * 55.0)

        for s_idx in range(total_steps):
            i0 = int(round(s_idx * step_s * SAMPLE_RATE))
            step_in_bar = s_idx % 16
            if step_in_bar % 4 == 0:
                end = min(n_samples, i0 + kick_len)
                mix[i0:end] += kick[:end - i0] * 0.65
            if step_in_bar in (4, 12):
                end = min(n_samples, i0 + snare_len)
                mix[i0:end] += snare[:end - i0] * 0.45
            if step_in_bar % 2 == 1 or (s_idx // 16 >= 4):
                end = min(n_samples, i0 + hat_len)
                mix[i0:end] += hat[:end - i0] * (0.16 if step_in_bar % 2 == 1 else 0.08)

        # Soft-clip master glue for punchy AAA loudness
        mix = np.tanh(mix * 1.15) * 0.85
        self.music_sound = _to_sound(mix, 1.0)
        # Deep low-pass muffled soundtrack stem for Sensory Boost slow-motion
        muffled = _lowpass(mix, 0.035) * 1.15
        self.music_slowmo_sound = _to_sound(muffled, 1.0)
