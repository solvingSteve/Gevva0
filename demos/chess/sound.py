"""Procedural Chess audio effects synthesized in memory with NumPy + pygame.mixer."""

from __future__ import annotations

import numpy as np
import pygame


def _envelope(n: int, sr: int, attack_s: float = 0.002, decay_power: float = 2.0) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    atk_n = max(1, min(n // 4, int(round(attack_s * sr))))
    env = np.power(1.0 - t, decay_power)
    env[:atk_n] *= np.linspace(0.0, 1.0, atk_n)
    return env


class ChessSound:
    """Self-contained procedural wooden chess sound effects with graceful headless fallback."""

    def __init__(self, muted: bool = False) -> None:
        self.muted = bool(muted)
        self.enabled = False
        self._sounds: dict[str, pygame.mixer.Sound] = {}
        self._init_mixer()

    def _init_mixer(self) -> None:
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)
            sr = int(pygame.mixer.get_init()[0])
            self._build_sounds(sr)
            self.enabled = True
        except Exception:
            self.enabled = False
            self._sounds.clear()

    def _to_sound(self, mono: np.ndarray, gain: float = 0.45) -> pygame.mixer.Sound:
        clipped = np.clip(mono * gain, -1.0, 1.0)
        pcm = (clipped * 32767.0).astype(np.int16)
        return pygame.mixer.Sound(buffer=pcm.tobytes())

    def _thock(self, sr: int, dur_s: float = 0.065, f0: float = 210.0, f1: float = 95.0) -> np.ndarray:
        n = max(16, int(round(dur_s * sr)))
        freqs = np.geomspace(f0, f1, n)
        phase = 2.0 * np.pi * np.cumsum(freqs) / float(sr)
        body = np.sin(phase) + 0.35 * np.sin(2.4 * phase)
        rng = np.random.default_rng(7)
        click_n = min(n, int(0.008 * sr))
        click = np.zeros(n, dtype=np.float64)
        click[:click_n] = rng.normal(0.0, 0.35, click_n) * np.linspace(1.0, 0.0, click_n)
        return (body * _envelope(n, sr, attack_s=0.001, decay_power=3.2)) + click

    def _build_sounds(self, sr: int) -> None:
        # 1. Quiet wooden move
        self._sounds["move"] = self._to_sound(self._thock(sr, dur_s=0.065, f0=220.0, f1=90.0), gain=0.45)

        # 2. Capture: crisp higher wooden clack
        c1 = self._thock(sr, dur_s=0.055, f0=340.0, f1=130.0)
        c2 = self._thock(sr, dur_s=0.045, f0=270.0, f1=110.0)
        pad = np.zeros(int(0.018 * sr), dtype=np.float64)
        self._sounds["capture"] = self._to_sound(np.concatenate([c1, pad]) + np.concatenate([pad, c2]) * 0.65, gain=0.50)

        # 3. Castle: double wooden thock
        gap = np.zeros(int(0.065 * sr), dtype=np.float64)
        t1 = self._thock(sr, dur_s=0.055, f0=220.0, f1=95.0)
        t2 = self._thock(sr, dur_s=0.060, f0=195.0, f1=85.0)
        self._sounds["castle"] = self._to_sound(np.concatenate([t1, gap, t2]), gain=0.45)

        # 4. Check: subtle alert ping + thock
        n_chk = int(0.14 * sr)
        t = np.arange(n_chk, dtype=np.float64) / float(sr)
        ping = (np.sin(2.0 * np.pi * 660.0 * t) + 0.4 * np.sin(2.0 * np.pi * 990.0 * t)) * _envelope(
            n_chk, sr, attack_s=0.002, decay_power=2.6
        )
        base = self._thock(sr, dur_s=0.060, f0=240.0, f1=100.0)
        mix = ping * 0.45
        mix[: len(base)] += base * 0.65
        self._sounds["check"] = self._to_sound(mix, gain=0.45)

        # 5. Promotion: bright rising chime
        chunks = []
        for freq in (523.25, 659.25, 783.99):
            nn = int(0.06 * sr)
            tt = np.arange(nn, dtype=np.float64) / float(sr)
            chunks.append(np.sin(2.0 * np.pi * freq * tt) * _envelope(nn, sr, attack_s=0.003, decay_power=1.8))
        self._sounds["promote"] = self._to_sound(np.concatenate(chunks), gain=0.40)

        # 6. Game over: warm resolved chord
        n_end = int(0.28 * sr)
        te = np.arange(n_end, dtype=np.float64) / float(sr)
        chord = (
            0.5 * np.sin(2.0 * np.pi * 392.0 * te)
            + 0.35 * np.sin(2.0 * np.pi * 493.88 * te)
            + 0.35 * np.sin(2.0 * np.pi * 587.33 * te)
        ) * _envelope(n_end, sr, attack_s=0.005, decay_power=2.0)
        self._sounds["game_over"] = self._to_sound(chord, gain=0.42)

        # 7. Low time tick
        n_tick = int(0.03 * sr)
        tt = np.arange(n_tick, dtype=np.float64) / float(sr)
        tick = np.sin(2.0 * np.pi * 1100.0 * tt) * _envelope(n_tick, sr, attack_s=0.001, decay_power=3.5)
        self._sounds["low_time"] = self._to_sound(tick, gain=0.30)

    def play(self, key: str) -> None:
        if self.muted or not self.enabled:
            return
        snd = self._sounds.get(key)
        if snd is not None:
            try:
                snd.play()
            except Exception:
                pass
