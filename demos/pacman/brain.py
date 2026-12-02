"""
Gevva0 Pac-Man Brain Adapter powered by the universal DecisionBridge.

Architectural boundary:
- DecisionBridge (src/gevva0/bridge.py) standardizes Gevva0's core strengths:
  pinned KV cache prefixes, multi-sequence cyclic debiasing, logit marginalization,
  and bounded CoT verification into a reusable, calibrated engine.
- brain.py formats Pac-Man route cards (tactics -> DecisionRequest) and translates
  verdicts (DecisionResult) into joystick actions for the Pilot and telemetry for the HUD.
"""

from __future__ import annotations

import json
import random
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gevva0.bridge import DecisionBridge, DecisionRequest, DecisionResult

# Backwards compatibility alias
Decision = DecisionResult

DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL"
DEFAULT_MODEL_PATH = DEFAULT_MODEL_DIR / "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"
DEFAULT_PROFILE_PATH = DEFAULT_MODEL_DIR / "model-calibration.json"
RULEBOOK = """You are the tactical decision core of an arcade Pac-Man agent.
At each junction, evaluate the candidate route options (A, B, C, D) and select the single best letter.

Telemetry Fields:
- status: SAFE (uncontested) > TIGHT (active pursuit, limited margin) > TRAPPED (dead-end pocket / closing pincer) > DEADLY (immediate collision).
- room: Free tiles reachable ahead of dangerous ghosts. Higher room guarantees future escape branching.
- gap: Tile head-start over closest dangerous ghost ("clear" = uncontested). Gap < 2 is high-risk.
- tunnel: Route enters warp tunnel (ghosts move at half speed; high evasion value).
- power: Distance to power pellet (HIGH/REQUIRED = must consume now; LOW = conserve for defense).
- eat: Vulnerable blue ghost catchable before recovery (multiplies score).
- dots: path (immediate pellets to next junction), near (route distance to closest remaining pellet in maze), ahead (pellets within 14 tiles).
- fruit: Bonus target distance.
- CLEARS_LEVEL: Route eats the final remaining pellet(s) without dying, immediately clearing the board and freezing all ghosts (100% safe win).
- REVERSE: 180-degree turnaround.

Hierarchical Decision Rules (Strict Priority Cascade 1 -> 6):
1. LEVEL-CLEAR WIN LOCK (Immediate Victory):
   - If any non-DEADLY route has CLEARS_LEVEL, select it immediately (tie-break by shortest "near" distance). Eating the last pellet clears the board and freezes all ghosts safely.
2. ZERO-COLLISION SURVIVAL (Absolute Constraint):
   - Immediately eliminate DEADLY and TRAPPED routes if any SAFE or TIGHT route exists.
   - If all options are threatened, maximize: (gap * 2 + room). Prioritize tunnel routes.
   - If multiple routes are safe, eliminate REVERSE to maintain forward momentum and avoid loops.
3. BLUE GHOST PREDATION:
   - Select an "eat" route if status is SAFE or TIGHT (gap >= 2) to harvest bonus points.
4. STRATEGIC POWER PELLET GATING:
   - If power is HIGH/REQUIRED, take the power pellet immediately.
   - If power is LOW, avoid the power pellet to preserve it, unless no other safe dots exist.
5. DOT SWEEP & PATH MOMENTUM:
   - Maximize dots path. If dots path is 0 (or tied), select the route that strictly minimizes "near" distance to remaining dots.
   - Do not prioritize empty room over dots. Never select REVERSE if a forward route is safe.
6. BONUS HARVEST:
   - Take fruit only if route status is SAFE.

Decision: The single best candidate letter (A, B, C, or D) is:"""

COT_PROMPT = "\nVerification (eliminate DEADLY/TRAPPED, compare near/dots/room): "
COT_CONCLUSION = "\nBest option:"



@dataclass
class ModelProfile:
    temperature: float = 4.6045        # Standalone LLM Platt temperature (LUMEN=OFF)
    temperature_llm: float = 1.4500    # Bayesian Fuser temperature for Tier 1 LUMEN
    w_lumen: float = 2.5900            # LUMEN invariant resonance weight
    lambda_veto: float = 100.0         # Cellular Automata veto penalty
    cot_threshold: float = 0.50        # Tier 2 CoT escalation gate threshold
    bias_offsets: dict[str, float] = field(default_factory=dict)
    cot_max_tokens: int = 24
    raw: dict = field(default_factory=dict)
    path: Path | None = None

    @classmethod
    def load(cls, path: Path | None = None, model_path: Path | None = None) -> "ModelProfile":
        resolved_path = None
        if path is not None and Path(path).is_file():
            resolved_path = Path(path)
        else:
            try:
                from gevva0.config import find_model_calibration_path
                resolved_path = find_model_calibration_path(model_path or DEFAULT_MODEL_PATH)
            except Exception:
                pass
            if resolved_path is None or not resolved_path.is_file():
                cand = DEFAULT_MODEL_DIR / "model-calibration.json"
                if cand.is_file():
                    resolved_path = cand

        if resolved_path is None or not resolved_path.exists():
            return cls()

        data = json.loads(resolved_path.read_text(encoding="utf-8"))
        pac = data.get("pacman", {}) if isinstance(data.get("pacman"), dict) else {}

        temp_standalone = float(pac.get("temperature", data.get("temperature", 4.6045)))
        temp_fuser = float(pac.get("temperature_llm", data.get("temperature_llm", 1.450)))
        w_lumen = float(pac.get("w_lumen", data.get("w_lumen", 2.59)))
        lambda_veto = float(pac.get("lambda_veto", data.get("lambda_veto", 100.0)))
        cot_th = float(pac.get("cot_threshold", data.get("cot_threshold", 0.50)))
        bias = {k: float(v) for k, v in pac.get("bias_offsets", data.get("bias_offsets", {})).items()}

        return cls(
            temperature=temp_standalone,
            temperature_llm=temp_fuser,
            w_lumen=w_lumen,
            lambda_veto=lambda_veto,
            cot_threshold=cot_th,
            bias_offsets=bias,
            cot_max_tokens=int(pac.get("cot_max_tokens", 32)),
            raw=data,
            path=resolved_path,
        )

    def calibrate(self, logits: np.ndarray, labels: list[str]) -> np.ndarray:
        z = np.asarray(logits, dtype=np.float64).copy()
        for i, l in enumerate(labels):
            z[i] -= self.bias_offsets.get(l, 0.0)
        return z / max(self.temperature, 1e-3)


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    e = np.exp(z - z.max())
    return e / e.sum()


class BaseBrain:
    name = "brain"
    simulated = False

    def __init__(self):
        self.ready = False
        self.loading = True
        self.error: str | None = None
        self.model_name = ""
        self.latencies: deque[float] = deque(maxlen=400)
        self.total_decisions = 0
        self.mode_counts: dict[str, int] = {}
        self.history: deque[DecisionResult] = deque(maxlen=80)
        self.cot_latency_ms = 260.0
        self.log_path: Path | None = None
        self._log_fh = None
        # 3-Tier Architecture & Dynamic Cartridge Controls
        self.use_lumen: bool = True
        self.pacman_cartridge: bool = False
        self.cot_enabled: bool = True
        self.active_cartridge_name: str | None = None
        self.cartridge_status_msg: str = "Standby (No pacman cartridge in cartridges/)"

    def latency_stats(self) -> tuple[float, float]:
        if not self.latencies:
            return 0.0, 0.0
        arr = np.asarray(self.latencies)
        return float(np.percentile(arr, 50)), float(np.percentile(arr, 95))

    def open_log(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path = path
        self._log_fh = open(path, "a", encoding="utf-8")

    def _log(self, sit, d: DecisionResult):
        if not self._log_fh:
            return
        rec = {
            "t": round(getattr(sit, "created", 0.0), 3),
            "serial": getattr(sit, "serial", d.serial),
            "labels": getattr(sit, "labels", list(d.probs.keys())),
            "suffix": getattr(sit, "suffix", ""),
            "letter": d.letter,
            "probs": d.probs,
            "mode": d.mode,
            "latency_ms": round(d.latency_ms, 2),
            "raw_logits": d.raw_logits,
            "threat": getattr(sit, "threat_alert", False),
            "cot": d.cot_text,
        }
        self._log_fh.write(json.dumps(rec) + "\n")
        self._log_fh.flush()

    def _record_decision(self, sit, d: DecisionResult):
        self.latencies.append(d.latency_ms)
        if d.mode == "cot_verified":
            self.cot_latency_ms = 0.8 * self.cot_latency_ms + 0.2 * d.latency_ms
        self.total_decisions += 1
        self.mode_counts[d.mode] = self.mode_counts.get(d.mode, 0) + 1
        self.history.append(d)
        self._log(sit, d)

    def shutdown(self):
        if self._log_fh:
            self._log_fh.close()


class Gevva0Brain(BaseBrain):
    """
    Pac-Man tactical brain adapter powered by the universal DecisionBridge.
    Formats route options into DecisionRequest and decodes DecisionResult across the 3-Tier Cascade:
      Tier 0: Static rules (not needed for Pac-Man)
      Tier 1: LUMEN Neuro-Symbolic Invariants + Gemma 4 Fast-Path Logits
      Tier 2: Gemma 4 Bounded CoT Verification
    """
    name = "Gevva0"

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        profile_path: Path = DEFAULT_PROFILE_PATH,
        cyclic_debias: bool = False,
        cot: bool = True,
        cot_threshold: float | None = None,
        temperature: float | None = None,
        use_lumen: bool = True,
        pacman_cartridge: bool | None = None,
    ):
        super().__init__()
        self.model_path = Path(model_path)
        self.profile = ModelProfile.load(profile_path)
        if cot_threshold is not None:
            self.profile.cot_threshold = cot_threshold
        if temperature is not None:
            self.profile.temperature = temperature
        self.cyclic_debias = cyclic_debias
        self.cot_enabled = cot
        self.use_lumen = use_lumen
        self.bridge: DecisionBridge | None = None
        self.model_name = "Gemma 4 26B-A4B (QAT Q4_K_XL)"
        self.prefix_tokens = 0
        self._current_poll: Callable[[], DecisionResult | None] | None = None
        self._pending_sit = None
        self._check_cartridge_status()
        # Automatically enable & load any 'pacman' cartridge when pacman_cartridge is not explicitly disabled
        if pacman_cartridge is None:
            self.pacman_cartridge = bool(self.use_lumen and "Available:" in self.cartridge_status_msg)
        else:
            self.pacman_cartridge = bool(pacman_cartridge)
        if self.pacman_cartridge and "Available:" in self.cartridge_status_msg:
            name = self.cartridge_status_msg.split("Available:", 1)[-1].rstrip(")").strip()
            self.active_cartridge_name = name
            self.cartridge_status_msg = f"Loaded: {name}"

    def _check_cartridge_status(self) -> None:
        """Check if any folder containing 'pacman' exists in cartridge directories."""
        found = None
        if self.bridge is not None:
            found = self.bridge.find_pacman_cartridge()
        else:
            candidates = [
                Path("cartridges"),
                Path(__file__).resolve().parents[2] / "cartridges",
            ]
            for cdir in candidates:
                if cdir.is_dir():
                    for item in sorted(cdir.iterdir()):
                        if item.is_dir() and "pacman" in item.name.lower():
                            found = item
                            break
                    if found is not None:
                        break
        if found is not None:
            self.cartridge_status_msg = f"Standby (Available: {found.name})"
        else:
            self.cartridge_status_msg = "Standby (No pacman cartridge in cartridges/)"

    def set_use_lumen(self, enabled: bool) -> None:
        self.use_lumen = bool(enabled)
        if not self.use_lumen and self.pacman_cartridge:
            self.set_pacman_cartridge(False)
        if self.bridge is not None:
            self.bridge.set_use_lumen(self.use_lumen)

    def set_cot_enabled(self, enabled: bool) -> None:
        self.cot_enabled = bool(enabled)
        if self.bridge is not None:
            self.bridge.set_allow_cot(self.cot_enabled)

    def set_pacman_cartridge(self, enabled: bool) -> bool:
        self.pacman_cartridge = bool(enabled)
        if self.pacman_cartridge:
            if not self.use_lumen:
                self.use_lumen = True
                if self.bridge is not None:
                    self.bridge.set_use_lumen(True)
            return self.reload_pacman_cartridge()
        else:
            return self.unload_pacman_cartridge()

    def reload_pacman_cartridge(self) -> bool:
        """Reloads cartridge state: scans for a folder containing 'pacman', loads it if present."""
        self._current_poll = None
        self._pending_sit = None
        if self.bridge is None:
            self._check_cartridge_status()
            return False

        cart_path = self.bridge.find_pacman_cartridge()
        if cart_path is not None:
            res = self.bridge.load_pacman_cartridge()
            if res is not None:
                self.active_cartridge_name = cart_path.name
                self.cartridge_status_msg = f"Loaded: {cart_path.name}"
                return True
        self.active_cartridge_name = None
        self.cartridge_status_msg = "Standby (No pacman cartridge in cartridges/)"
        return False

    def unload_pacman_cartridge(self) -> bool:
        if self.bridge is not None:
            self.bridge.unload_pacman_cartridge()
        self.active_cartridge_name = None
        self._check_cartridge_status()
        return True

    def load(self):
        try:
            t0 = time.perf_counter()
            self.bridge = DecisionBridge(
                model_path=self.model_path,
                system_prompt=RULEBOOK,
                temperature=self.profile.temperature,
                temperature_llm=self.profile.temperature_llm,
                w_lumen=self.profile.w_lumen,
                lambda_veto=self.profile.lambda_veto,
                cot_threshold=self.profile.cot_threshold if self.cot_enabled else 0.0,
                cot_max_tokens=self.profile.cot_max_tokens,
                bias_offsets=self.profile.bias_offsets,
                cot_prompt=COT_PROMPT,
                cot_conclusion=COT_CONCLUSION,
                use_lumen=self.use_lumen,
                load_pacman_cartridge=self.pacman_cartridge,
            )
            self.prefix_tokens = self.bridge.prefix_tokens
            if self.pacman_cartridge:
                self.reload_pacman_cartridge()
            self.bridge.warmup(rounds=2)
            self.bridge.start_worker()
            self.ready = True
            profile_tag = self.profile.path.name if self.profile.path else "defaults"
            print(
                f"[Gevva0 Pac-Man] universal bridge online in {time.perf_counter() - t0:.1f}s | "
                f"Fuser T_llm={self.profile.temperature_llm:.3f} | Platt T={self.profile.temperature:.3f} | "
                f"w_lumen={self.profile.w_lumen:.2f} | CoT threshold={self.profile.cot_threshold:.2f} | "
                f"LUMEN={'ON' if self.use_lumen else 'OFF'} | profile={profile_tag}"
            )
        except Exception as exc:
            self.error = str(exc)
            print(f"[Gevva0 Pac-Man] universal bridge init failed: {exc}")
        finally:
            self.loading = False

    def load_async(self):
        threading.Thread(target=self.load, daemon=True, name="gevva0-loader").start()

    @property
    def busy(self) -> bool:
        if self.bridge is not None:
            return self.bridge.busy or self._current_poll is not None
        return False

    def _build_request(self, sit, allow_cot: bool) -> DecisionRequest:
        return DecisionRequest(
            state_text=sit.header,
            options=[o.card() for o in sit.options],
            custom_labels=sit.labels,
            allow_cot=self.cot_enabled and allow_cot,
            cyclic_debias=self.cyclic_debias,
            serial=sit.serial,
            use_lumen=self.use_lumen,
            pacman_cartridge=self.pacman_cartridge,
            metadata={"sit": sit, "threat_alert": sit.threat_alert},
        )

    def submit(self, sit, allow_cot: bool):
        """Non-blocking asynchronous submission to DecisionBridge."""
        if self.bridge is None:
            return
        req = self._build_request(sit, allow_cot)
        self._pending_sit = sit
        self._current_poll = self.bridge.submit_async(req)

    def poll(self) -> tuple[object, DecisionResult] | None:
        """Polls GPU worker status. Returns (Situation, DecisionResult) when complete."""
        if self._current_poll is None:
            return None
        res = self._current_poll()
        if res is not None:
            self._current_poll = None
            sit = res.metadata.get("sit", self._pending_sit)
            self._pending_sit = None
            self._record_decision(sit, res)
            return (sit, res)
        return None

    def decide(self, sit, allow_cot: bool = True) -> DecisionResult:
        """Synchronous decision route."""
        labels = sit.labels
        if len(labels) == 1:
            res = DecisionResult(
                choice_index=0,
                label=labels[0],
                choice_text=sit.options[0].card() if sit.options else labels[0],
                probs={labels[0]: 1.0},
                confidence=1.0,
                latency_ms=0.0,
                mode="forced",
                serial=sit.serial,
                metadata={"sit": sit},
                tier=0,
            )
        else:
            req = self._build_request(sit, allow_cot)
            res = self.bridge.decide(req)
        self._record_decision(sit, res)
        return res

    def shutdown(self):
        super().shutdown()
        if self.bridge is not None:
            self.bridge.close()


class SimulatedBrain(BaseBrain):
    """GPU-free stand-in. Scores options with the reference heuristic; clearly labelled SIMULATED."""
    name = "Simulated"
    simulated = True

    def __init__(
        self,
        latency_ms: tuple[float, float] = (22.0, 34.0),
        seed: int = 0,
        use_lumen: bool = True,
        pacman_cartridge: bool | None = None,
        cot: bool = True,
    ):
        super().__init__()
        self.model_name = "SIMULATED (heuristic stand-in, no GPU)"
        self.lat = latency_ms
        self.rng = random.Random(seed)
        self.realtime = True
        self._req = None
        self._res: tuple[object, DecisionResult] | None = None
        self._busy = False
        self._cv = threading.Condition()
        self._stop = False
        self._thread: threading.Thread | None = None
        self.use_lumen = use_lumen
        self.cot_enabled = cot
        self._check_cartridge_status()
        if pacman_cartridge is None:
            self.pacman_cartridge = bool(self.use_lumen and "Available:" in self.cartridge_status_msg)
        else:
            self.pacman_cartridge = bool(pacman_cartridge)
        if self.pacman_cartridge:
            self.reload_pacman_cartridge()

    def _check_cartridge_status(self) -> None:
        candidates = [
            Path("cartridges"),
            Path(__file__).resolve().parents[2] / "cartridges",
        ]
        found = None
        for cdir in candidates:
            if cdir.is_dir():
                for item in sorted(cdir.iterdir()):
                    if item.is_dir() and "pacman" in item.name.lower():
                        found = item
                        break
                if found is not None:
                    break
        if found is not None:
            self.cartridge_status_msg = f"Standby (Available: {found.name})"
        else:
            self.cartridge_status_msg = "Standby (No pacman cartridge in cartridges/)"

    def set_use_lumen(self, enabled: bool) -> None:
        self.use_lumen = bool(enabled)
        if not self.use_lumen and self.pacman_cartridge:
            self.set_pacman_cartridge(False)

    def set_cot_enabled(self, enabled: bool) -> None:
        self.cot_enabled = bool(enabled)

    def set_pacman_cartridge(self, enabled: bool) -> bool:
        self.pacman_cartridge = bool(enabled)
        if self.pacman_cartridge:
            if not self.use_lumen:
                self.use_lumen = True
            return self.reload_pacman_cartridge()
        else:
            return self.unload_pacman_cartridge()

    def reload_pacman_cartridge(self) -> bool:
        self._check_cartridge_status()
        if "Available:" in self.cartridge_status_msg:
            name = self.cartridge_status_msg.split("Available:", 1)[-1].rstrip(")").strip()
            self.active_cartridge_name = name
            self.cartridge_status_msg = f"Loaded: {name}"
            return True
        self.active_cartridge_name = None
        self.cartridge_status_msg = "Standby (No pacman cartridge in cartridges/)"
        return False

    def unload_pacman_cartridge(self) -> bool:
        self.active_cartridge_name = None
        self._check_cartridge_status()
        return True

    def start(self):
        self._thread = threading.Thread(target=self._loop, daemon=True, name="simulated-brain")
        self._thread.start()

    @property
    def busy(self) -> bool:
        return self._busy or self._req is not None

    def load(self):
        self.ready = True
        self.loading = False

    def load_async(self):
        self.load()
        self.start()

    def submit(self, sit, allow_cot: bool):
        with self._cv:
            self._req = (sit, allow_cot)
            self._cv.notify()

    def poll(self) -> tuple[object, DecisionResult] | None:
        with self._cv:
            r, self._res = self._res, None
            return r

    def _loop(self):
        while True:
            with self._cv:
                while self._req is None and not self._stop:
                    self._cv.wait(0.5)
                if self._stop:
                    return
                sit, allow_cot = self._req
                self._req = None
                self._busy = True
            try:
                d = self.decide(sit, allow_cot)
                with self._cv:
                    self._res = (sit, d)
            except Exception as exc:
                print(f"[SimulatedBrain] inference error: {exc}")
            finally:
                self._busy = False

    def decide(self, sit, allow_cot: bool = True) -> DecisionResult:
        labels = sit.labels
        if len(labels) == 1:
            d = DecisionResult(
                choice_index=0,
                label=labels[0],
                choice_text=sit.options[0].card() if sit.options else labels[0],
                probs={labels[0]: 1.0},
                confidence=1.0,
                latency_ms=0.0,
                mode="forced",
                serial=sit.serial,
                metadata={"sit": sit},
                tier=0,
            )
        else:
            from tactics import heuristic_utility
            u = np.array([heuristic_utility(o, sit) for o in sit.options], dtype=np.float64) / 12.0
            lumen_telem = None
            if self.use_lumen and self.pacman_cartridge and self.active_cartridge_name:
                try:
                    from gevva0.tier1_lumen import _ensure_lumen_on_sys_path
                    _ensure_lumen_on_sys_path()
                    from lumen.core.cartridge import evaluate_pacman_strategy_cartridge
                    opt_dict = {o.key: o.card() for o in sit.options}
                    cart_res = evaluate_pacman_strategy_cartridge(None, sit.header, "", opt_dict)
                    if cart_res and cart_res.get("matched"):
                        for idx_k, l_key in enumerate(labels):
                            b_val = float(cart_res["bonus_map"].get(l_key, 0.0))
                            v_ca = float(cart_res["v_ca_map"].get(l_key, 0.0))
                            if v_ca >= 0.99:
                                u[idx_k] -= 100.0
                            elif b_val > 0:
                                u[idx_k] += b_val * 1.5
                        lumen_telem = cart_res
                except Exception:
                    pass
            p = softmax(u)
            lat = self.rng.uniform(*self.lat)
            if self.realtime:
                time.sleep(lat / 1000.0)
            top = int(np.argmax(p))
            conf = float(p[top])

            # Determine mode and tier based on active settings
            tier = 1
            mode = "tier1_lumen" if self.use_lumen else "fast_path"
            cot_text = None

            # Simulate CoT escalation if enabled and confidence is moderate/low (unless Pac-Man Cartridge locked EXIT_1)
            effective_allow_cot = allow_cot and self.cot_enabled
            if effective_allow_cot and (conf < 0.60 or (sit.threat_alert and not self.pacman_cartridge)):
                tier = 2
                mode = "cot_verified"
                cot_text = f"Simulated Tier 2 CoT: safe outs verified, eliminated danger corridors."
                # CoT slightly boosts confidence
                p[top] = min(0.99, conf + 0.15)
                p = p / np.sum(p)
                conf = float(p[top])

            p_sorted = np.sort(p)[::-1]
            runner_up = float(p_sorted[1]) if len(p_sorted) > 1 else 0.0
            margin = conf - runner_up
            entropy = -float(np.sum(p * np.log(p + 1e-9)))

            d = DecisionResult(
                choice_index=top,
                label=labels[top],
                choice_text=sit.options[top].card(),
                probs={l: float(x) for l, x in zip(labels, p)},
                confidence=conf,
                latency_ms=lat if tier == 1 else lat + 65.0,
                mode=mode,
                tier=tier,
                cot_text=cot_text,
                raw_logits=[float(x) for x in u],
                serial=sit.serial,
                metadata={"sit": sit},
                entropy=entropy,
                margin=margin,
                lumen_telemetry=lumen_telem,
                cartridge_name=self.active_cartridge_name,
            )
        self._record_decision(sit, d)
        return d

    def shutdown(self):
        with self._cv:
            self._stop = True
            self._cv.notify()
        super().shutdown()
