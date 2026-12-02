"""
Procedural Retro Arcade Sound Engine for Gevva0 Pac-Man.

Synthesizes classic Namco-WSG style waveforms in memory using NumPy and plays
them through pygame.mixer with zero external audio assets. Gracefully falls
back to no-ops if an audio device is unavailable (e.g., headless CI).
"""

from __future__ import annotations

import math

import numpy as np
import pygame

_SEMITONES = {
    "C": 0, "C#": 1, "DB": 1,
    "D": 2, "D#": 3, "EB": 3,
    "E": 4,
    "F": 5, "F#": 6, "GB": 6,
    "G": 7, "G#": 8, "AB": 8,
    "A": 9, "A#": 10, "BB": 10,
    "B": 11,
}


def _note_freq(name: str) -> float:
    """Return equal-temperament frequency in Hz for a scientific pitch name (e.g. 'F#5')."""
    s = name.strip().upper()
    if len(s) >= 2 and s[1] in ("#", "B") and not s[1].isdigit():
        pitch, octave = s[:2], int(s[2:])
    else:
        pitch, octave = s[:1], int(s[1:])
    midi = (octave + 1) * 12 + _SEMITONES[pitch]
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def _wsg(phase: np.ndarray) -> np.ndarray:
    """Warm soft-clipped Namco-WSG style arcade waveform."""
    norm = math.tanh(2.1)
    core = np.tanh(2.1 * np.sin(phase)) / norm
    harmonic = 0.14 * np.sin(2.0 * phase)
    return np.clip((core + harmonic) / 1.12, -1.0, 1.0)


def _triangle(phase: np.ndarray) -> np.ndarray:
    """Smooth triangle waveform for warm arcade bass and sirens."""
    return (2.0 / np.pi) * np.arcsin(np.sin(phase))


def _envelope(n: int, sr: int, attack_s: float = 0.005, release_s: float = 0.015) -> np.ndarray:
    """Smooth cosine-tapered attack/release envelope to prevent clicks."""
    env = np.ones(n, dtype=np.float64)
    if n <= 1:
        return env
    atk = min(n // 2, max(1, int(round(attack_s * sr))))
    rel = min(n // 2, max(1, int(round(release_s * sr))))
    env[:atk] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, atk, endpoint=False)))
    env[-rel:] = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, rel, endpoint=True)))
    return env


def _phase_from_freq(freq_arr: np.ndarray, sr: int) -> np.ndarray:
    """Continuous accumulated phase (radians) for a time-varying frequency curve."""
    return 2.0 * np.pi * np.cumsum(freq_arr) / float(sr)


def _seamless_loop_phase(freq_arr: np.ndarray, sr: int) -> np.ndarray:
    """Phase curve rescaled to an exact integer number of cycles for click-free looping."""
    dphi = 2.0 * np.pi * freq_arr / float(sr)
    total = float(np.sum(dphi))
    if total <= 0.0:
        return np.zeros_like(freq_arr)
    n_cycles = max(1, round(total / (2.0 * np.pi)))
    scaled = dphi * ((2.0 * np.pi * n_cycles) / total)
    phase = np.empty_like(scaled)
    phase[0] = 0.0
    if len(scaled) > 1:
        phase[1:] = np.cumsum(scaled[:-1])
    return phase


def _render_sequence(
    notes: list[tuple[str | None, float]],
    unit_s: float,
    sr: int,
    wave: str = "wsg",
    gate: float = 0.82,
) -> np.ndarray:
    """Render a sequence of (note_name_or_None, beats) into a mono float buffer."""
    chunks: list[np.ndarray] = []
    osc = _wsg if wave == "wsg" else _triangle
    for note, beats in notes:
        n = max(1, int(round(beats * unit_s * sr)))
        if note is None:
            chunks.append(np.zeros(n, dtype=np.float64))
            continue
        freq = _note_freq(note)
        n_sound = max(2, min(n, int(round(n * gate))))
        t = np.arange(n_sound, dtype=np.float64) / float(sr)
        sig = osc(2.0 * np.pi * freq * t) * _envelope(n_sound, sr, attack_s=0.004, release_s=0.012)
        if n_sound < n:
            pad = np.zeros(n - n_sound, dtype=np.float64)
            sig = np.concatenate([sig, pad])
        chunks.append(sig)
    return np.concatenate(chunks) if chunks else np.zeros(1, dtype=np.float64)


def _sweep_segment(f0: float, f1: float, dur_s: float, sr: int, exp: bool = False) -> np.ndarray:
    """Generate a frequency sweep frequency trajectory array."""
    n = max(2, int(round(dur_s * sr)))
    if exp:
        return np.geomspace(max(1.0, f0), max(1.0, f1), n)
    return np.linspace(f0, f1, n)


class PacmanSound:
    """Self-contained procedural sound effects and ambient siren manager for Pac-Man."""

    EXPECTED_KEYS = (
        "start",
        "waka_1",
        "waka_2",
        "energizer",
        "ghost_eaten_1",
        "ghost_eaten_2",
        "ghost_eaten_3",
        "ghost_eaten_4",
        "fruit",
        "death",
        "level_clear",
        "game_over",
        "ui_on",
        "ui_off",
        "siren_0",
        "siren_1",
        "siren_2",
        "siren_3",
        "fright",
        "fright_flash",
        "eyes",
    )

    def __init__(self, enabled: bool = True, master_volume: float = 0.85):
        self.muted = not enabled
        self.master_volume = max(0.0, min(1.0, float(master_volume)))
        self.available = False
        self._channels: dict[str, pygame.mixer.Channel] = {}
        self.sounds: dict[str, pygame.mixer.Sound] = {}
        self._waka_toggle = False
        self._current_ambient: str | None = None
        self._paused = False
        self.start_duration = 2.4

        try:
            init_info = pygame.mixer.get_init()
            if init_info is None:
                pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
                init_info = pygame.mixer.get_init()
            if init_info is None:
                return
            freq, fmt, nch = init_info
            if fmt != -16:
                pygame.mixer.quit()
                pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
                init_info = pygame.mixer.get_init()
                if init_info is None:
                    return
                freq, fmt, nch = init_info

            pygame.mixer.set_num_channels(max(8, pygame.mixer.get_num_channels()))
            self._channels = {
                "ambient": pygame.mixer.Channel(0),
                "chomp": pygame.mixer.Channel(1),
                "fx": pygame.mixer.Channel(2),
                "jingle": pygame.mixer.Channel(3),
                "ui": pygame.mixer.Channel(4),
            }
            self._synthesize_bank(sr=int(freq), nch=int(nch))
            self.available = True
        except Exception:
            self.available = False
            self._channels.clear()
            self.sounds.clear()

    def _to_sound(self, mono: np.ndarray, volume: float, sr: int, nch: int) -> pygame.mixer.Sound:
        clipped = np.clip(mono, -1.0, 1.0)
        scale = max(0.0, min(1.0, volume * self.master_volume)) * 32767.0
        pcm = (clipped * scale).astype(np.int16)
        if nch > 1:
            pcm = np.repeat(pcm[:, None], nch, axis=1)
        pcm = np.ascontiguousarray(pcm)
        return pygame.mixer.Sound(buffer=pcm.tobytes())

    def _synthesize_bank(self, sr: int, nch: int) -> None:
        # 1. Iconic two-voice Pac-Man intro theme (~2.40s)
        unit_s = 0.075
        lead_notes = [
            ("B4", 1), ("B5", 1), ("F#5", 1), ("D#5", 1), ("B5", 0.5), ("F#5", 1.5), ("D#5", 2),
            ("C5", 1), ("C6", 1), ("G5", 1), ("E5", 1), ("C6", 0.5), ("G5", 1.5), ("E5", 2),
            ("B4", 1), ("B5", 1), ("F#5", 1), ("D#5", 1), ("B5", 0.5), ("F#5", 1.5), ("D#5", 2),
            ("D#5", 0.5), ("E5", 0.5), ("F5", 1), ("F5", 0.5), ("F#5", 0.5), ("G5", 1),
            ("G5", 0.5), ("G#5", 0.5), ("A5", 1), ("B5", 2),
        ]
        bass_notes = [
            ("B2", 3), ("B3", 1), ("B2", 3), ("B3", 1),
            ("C3", 3), ("C4", 1), ("C3", 3), ("C4", 1),
            ("B2", 3), ("B3", 1), ("B2", 3), ("B3", 1),
            ("F#3", 2), ("G#3", 2), ("A#3", 2), ("B3", 2),
        ]
        lead = _render_sequence(lead_notes, unit_s, sr, wave="wsg", gate=0.84)
        bass = _render_sequence(bass_notes, unit_s, sr, wave="tri", gate=0.90)
        n_start = max(len(lead), len(bass))
        if len(lead) < n_start:
            lead = np.pad(lead, (0, n_start - len(lead)))
        if len(bass) < n_start:
            bass = np.pad(bass, (0, n_start - len(bass)))
        start_mono = (lead + 0.55 * bass) / 1.45
        start_mono *= _envelope(len(start_mono), sr, attack_s=0.004, release_s=0.025)
        self.start_duration = len(start_mono) / float(sr)
        self.sounds["start"] = self._to_sound(start_mono, 0.32, sr, nch)

        # 2. Alternating waka-waka dot chomp (~0.082s)
        w1_freq = np.concatenate([
            _sweep_segment(240.0, 520.0, 0.045, sr),
            _sweep_segment(520.0, 340.0, 0.037, sr),
        ])
        w1_mono = _wsg(_phase_from_freq(w1_freq, sr)) * _envelope(len(w1_freq), sr, 0.003, 0.010)
        self.sounds["waka_1"] = self._to_sound(w1_mono, 0.25, sr, nch)

        w2_freq = np.concatenate([
            _sweep_segment(480.0, 215.0, 0.045, sr),
            _sweep_segment(215.0, 330.0, 0.037, sr),
        ])
        w2_mono = _wsg(_phase_from_freq(w2_freq, sr)) * _envelope(len(w2_freq), sr, 0.003, 0.010)
        self.sounds["waka_2"] = self._to_sound(w2_mono, 0.25, sr, nch)

        # 3. Energizer power pellet chime/glide (~0.22s)
        e_steps = [330.0, 495.0, 660.0, 990.0]
        e_freq = np.concatenate([_sweep_segment(f, f * 1.08, 0.055, sr) for f in e_steps])
        e_mono = _wsg(_phase_from_freq(e_freq, sr)) * _envelope(len(e_freq), sr, 0.004, 0.020)
        self.sounds["energizer"] = self._to_sound(e_mono, 0.33, sr, nch)

        # 4. Ghost eaten rising combo sweeps (200 / 400 / 800 / 1600) (~0.38s)
        combo_ranges = [
            (260.0, 1080.0),
            (320.0, 1300.0),
            (390.0, 1560.0),
            (480.0, 1880.0),
        ]
        for idx, (f_lo, f_hi) in enumerate(combo_ranges, start=1):
            gf = _sweep_segment(f_lo, f_hi, 0.38, sr, exp=True)
            gm = _wsg(_phase_from_freq(gf, sr)) * _envelope(len(gf), sr, 0.005, 0.025)
            self.sounds[f"ghost_eaten_{idx}"] = self._to_sound(gm, 0.36, sr, nch)

        # 5. Fruit pickup bonus chirp (~0.24s)
        fr_freq = np.concatenate([
            _sweep_segment(520.0, 980.0, 0.06, sr),
            _sweep_segment(980.0, 620.0, 0.06, sr),
            _sweep_segment(620.0, 1240.0, 0.12, sr, exp=True),
        ])
        fr_mono = _wsg(_phase_from_freq(fr_freq, sr)) * _envelope(len(fr_freq), sr, 0.004, 0.020)
        self.sounds["fruit"] = self._to_sound(fr_mono, 0.32, sr, nch)

        # 6. Classic Pac-Man descending spiral death + final pops (~1.48s)
        pulses: list[np.ndarray] = []
        base_freqs = np.linspace(620.0, 165.0, 6)
        for bf in base_freqs:
            seg = np.concatenate([
                _sweep_segment(bf * 1.06, bf * 0.68, 0.095, sr),
                _sweep_segment(bf * 0.68, bf * 0.94, 0.085, sr),
            ])
            sig = _wsg(_phase_from_freq(seg, sr)) * _envelope(len(seg), sr, 0.004, 0.010)
            pulses.append(sig)
        gap = np.zeros(int(round(0.03 * sr)), dtype=np.float64)
        pop1_f = _sweep_segment(220.0, 95.0, 0.17, sr, exp=True)
        pop1 = _wsg(_phase_from_freq(pop1_f, sr)) * _envelope(len(pop1_f), sr, 0.004, 0.020)
        pop2_f = _sweep_segment(180.0, 75.0, 0.19, sr, exp=True)
        pop2 = _wsg(_phase_from_freq(pop2_f, sr)) * _envelope(len(pop2_f), sr, 0.004, 0.025)
        death_mono = np.concatenate(pulses + [gap, pop1, gap, pop2])
        self.sounds["death"] = self._to_sound(death_mono, 0.35, sr, nch)

        # 7. Level clear celebratory fanfare (~1.60s)
        clr_lead = _render_sequence(
            [
                ("B4", 0.5), ("D#5", 0.5), ("F#5", 0.5), ("B5", 0.5),
                ("G#5", 0.5), ("B5", 0.5), ("D#6", 1.0),
                ("C#6", 0.5), ("B5", 0.5), ("A#5", 0.5), ("B5", 2.5),
            ],
            0.20,
            sr,
            wave="wsg",
            gate=0.86,
        )
        clr_bass = _render_sequence(
            [
                ("B3", 2.0), ("E3", 2.0), ("F#3", 1.5), ("B3", 2.5),
            ],
            0.20,
            sr,
            wave="tri",
            gate=0.92,
        )
        n_clr = max(len(clr_lead), len(clr_bass))
        clr_lead = np.pad(clr_lead, (0, n_clr - len(clr_lead)))
        clr_bass = np.pad(clr_bass, (0, n_clr - len(clr_bass)))
        clr_mono = ((clr_lead + 0.55 * clr_bass) / 1.45) * _envelope(n_clr, sr, 0.005, 0.04)
        self.sounds["level_clear"] = self._to_sound(clr_mono, 0.33, sr, nch)

        # 8. Game Over descending retro cadence (~1.15s)
        go_notes = [("E4", 0.20), ("D#4", 0.20), ("D4", 0.20), ("C#4", 0.20)]
        go_head = _render_sequence(go_notes, 1.0, sr, wave="wsg", gate=0.85)
        tail_n = max(2, int(round(0.35 * sr)))
        t_tail = np.arange(tail_n, dtype=np.float64) / float(sr)
        tail_freq = _note_freq("C4") * (1.0 + 0.015 * np.sin(2.0 * np.pi * 6.5 * t_tail))
        go_tail = _wsg(_phase_from_freq(tail_freq, sr)) * _envelope(tail_n, sr, 0.005, 0.08)
        go_mono = np.concatenate([go_head, go_tail])
        self.sounds["game_over"] = self._to_sound(go_mono, 0.33, sr, nch)

        # 9. Minimal UI toggle blips (~0.055s)
        ui_on_f = np.concatenate([_sweep_segment(660.0, 660.0, 0.025, sr), _sweep_segment(990.0, 990.0, 0.030, sr)])
        ui_off_f = np.concatenate([_sweep_segment(780.0, 780.0, 0.025, sr), _sweep_segment(490.0, 490.0, 0.030, sr)])
        self.sounds["ui_on"] = self._to_sound(
            _wsg(_phase_from_freq(ui_on_f, sr)) * _envelope(len(ui_on_f), sr, 0.003, 0.010), 0.16, sr, nch
        )
        self.sounds["ui_off"] = self._to_sound(
            _wsg(_phase_from_freq(ui_off_f, sr)) * _envelope(len(ui_off_f), sr, 0.003, 0.010), 0.16, sr, nch
        )

        # 10. Seamless ambient loops (4 siren tiers, fright, fright_flash, eyes)
        siren_specs = [
            ("siren_0", 360.0, 470.0, 0.55, 0.12),
            ("siren_1", 410.0, 540.0, 0.45, 0.13),
            ("siren_2", 470.0, 620.0, 0.36, 0.14),
            ("siren_3", 540.0, 720.0, 0.28, 0.15),
        ]
        for key, f_lo, f_hi, period_s, vol in siren_specs:
            n = max(4, int(round(period_s * sr)))
            t_norm = np.linspace(0.0, 1.0, n, endpoint=False)
            lfo = 0.5 * (1.0 - np.cos(2.0 * np.pi * t_norm))
            freq_curve = f_lo + (f_hi - f_lo) * lfo
            phase = _seamless_loop_phase(freq_curve, sr)
            mono = 0.65 * _triangle(phase) + 0.35 * np.sin(phase)
            self.sounds[key] = self._to_sound(mono, vol, sr, nch)

        fright_specs = [
            ("fright", 170.0, 310.0, 0.16, 0.15),
            ("fright_flash", 210.0, 370.0, 0.11, 0.16),
        ]
        for key, f_lo, f_hi, period_s, vol in fright_specs:
            n = max(4, int(round(period_s * sr)))
            t_norm = np.linspace(0.0, 1.0, n, endpoint=False)
            lfo = 0.5 * (1.0 - np.cos(2.0 * np.pi * t_norm))
            freq_curve = f_lo + (f_hi - f_lo) * lfo
            phase = _seamless_loop_phase(freq_curve, sr)
            mono = _wsg(phase) * (0.85 + 0.15 * lfo)
            self.sounds[key] = self._to_sound(mono, vol, sr, nch)

        # Eyes retreating loop: 2 rapid descending sweeps in 0.36s with seamless boundary
        half_n = max(4, int(round(0.18 * sr)))
        eyes_f_half = np.geomspace(1150.0, 520.0, half_n)
        eyes_env_half = _envelope(half_n, sr, attack_s=0.008, release_s=0.012)
        eyes_freq = np.concatenate([eyes_f_half, eyes_f_half])
        eyes_env = np.concatenate([eyes_env_half, eyes_env_half])
        eyes_phase = _seamless_loop_phase(eyes_freq, sr)
        eyes_mono = _wsg(eyes_phase) * eyes_env
        self.sounds["eyes"] = self._to_sound(eyes_mono, 0.15, sr, nch)

    def _can_play(self) -> bool:
        return self.available and not self.muted and not self._paused

    def play_start(self) -> None:
        if not self._can_play():
            return
        self._channels["ambient"].stop()
        self._channels["chomp"].stop()
        self._current_ambient = None
        self._channels["jingle"].play(self.sounds["start"])

    def play_waka(self) -> None:
        if not self._can_play():
            return
        key = "waka_2" if self._waka_toggle else "waka_1"
        self._waka_toggle = not self._waka_toggle
        self._channels["chomp"].play(self.sounds[key])

    def play_energizer(self) -> None:
        if not self._can_play():
            return
        self._channels["fx"].play(self.sounds["energizer"])

    def play_ghost_eaten(self, combo: int = 1) -> None:
        if not self._can_play():
            return
        self._channels["ambient"].stop()
        self._current_ambient = None
        idx = max(1, min(4, int(combo)))
        self._channels["fx"].play(self.sounds[f"ghost_eaten_{idx}"])

    def play_fruit(self) -> None:
        if not self._can_play():
            return
        self._channels["fx"].play(self.sounds["fruit"])

    def play_death(self) -> None:
        if not self._can_play():
            return
        self._channels["ambient"].stop()
        self._channels["chomp"].stop()
        self._current_ambient = None
        self._channels["jingle"].play(self.sounds["death"])

    def play_level_clear(self) -> None:
        if not self._can_play():
            return
        self._channels["ambient"].stop()
        self._channels["chomp"].stop()
        self._current_ambient = None
        self._channels["jingle"].play(self.sounds["level_clear"])

    def play_game_over(self) -> None:
        if not self._can_play():
            return
        self._channels["ambient"].stop()
        self._channels["chomp"].stop()
        self._current_ambient = None
        self._channels["jingle"].play(self.sounds["game_over"])

    def play_ui_toggle(self, enabled: bool) -> None:
        if not self.available or self.muted:
            return
        self._channels["ui"].play(self.sounds["ui_on" if enabled else "ui_off"])

    def update_ambient(self, game) -> None:
        if not self.available:
            return
        if self.muted or self._paused:
            if self._current_ambient is not None:
                self._channels["ambient"].stop()
                self._current_ambient = None
            return

        if (
            game.game_over
            or game.dying > 0
            or game.level_clear_timer > 0
            or game.ready > 0
            or game.freeze > 0
            or self._channels["jingle"].get_busy()
        ):
            desired = None
        elif any(g.state in ("eyes", "entering") for g in game.ghosts):
            desired = "eyes"
        elif game.fright_timer > 0:
            desired = "fright_flash" if game.fright_flashing() else "fright"
        else:
            dots_left = game.dots_left
            if dots_left > 160:
                desired = "siren_0"
            elif dots_left > 100:
                desired = "siren_1"
            elif dots_left > 45:
                desired = "siren_2"
            else:
                desired = "siren_3"

        amb_ch = self._channels["ambient"]
        if desired != self._current_ambient:
            if desired is None:
                amb_ch.stop()
            else:
                amb_ch.play(self.sounds[desired], loops=-1)
            self._current_ambient = desired
        elif desired is not None and not amb_ch.get_busy():
            amb_ch.play(self.sounds[desired], loops=-1)

    def set_paused(self, paused: bool) -> None:
        self._paused = bool(paused)
        if not self.available:
            return
        if self._paused:
            pygame.mixer.pause()
        else:
            pygame.mixer.unpause()
            if self.muted:
                self.stop_all()

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        if self.muted:
            self.stop_all()
        return self.muted

    def stop_all(self) -> None:
        for ch in self._channels.values():
            ch.stop()
        self._current_ambient = None

    def reset(self) -> None:
        self.stop_all()
        self._waka_toggle = False
