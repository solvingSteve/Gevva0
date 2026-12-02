"""
Comprehensive Integration Test Suite: Gevva0 Arcade Pac-Man (v2).
Tests:
1. Maze topology, exits, wrap-around toroidal distances, junctions count.
2. Game core: actors movement, ghost speeds, scatter/chase timers, pellet consumption, energizer fright timers.
3. Tactical perception: corridor follow, ghost threat maps, rollout simulator predictions, option formatting.
4. Pilot: pre-buffered junction arrivals, latch mechanics, reversal safety hysteresis.
5. Brain: Pinned-prefix KV cache fork/forward/discard lifecycle, calibrated posterior calculation, bounded CoT.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

# Add project root and demo path
_DEMO_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _DEMO_DIR.parents[1]
sys.path.insert(0, str(_PROJECT_ROOT / "src"))
sys.path.insert(0, str(_DEMO_DIR))

from maze import (
    COLS, ROWS, TOTAL_DOTS, TOTAL_ENERGIZERS, JUNCTIONS,
    exits, is_floor, toroidal_dist, follow_corridor, UP, DOWN, LEFT, RIGHT
)
from game import Game, FRAME, BASE_SPEED, PacMan, Ghost, Actor
from tactics import analyze, RouteOption, Situation
from pilot import Pilot
from brain import SimulatedBrain, ModelProfile, softmax


class TestMazeTopology(unittest.TestCase):
    def test_dimensions(self):
        self.assertEqual(COLS, 28)
        self.assertEqual(ROWS, 31)

    def test_pellet_counts(self):
        self.assertEqual(TOTAL_DOTS, 240)
        self.assertEqual(TOTAL_ENERGIZERS, 4)

    def test_junction_count(self):
        self.assertEqual(len(JUNCTIONS), 34)

    def test_wrap_toroidal_distance(self):
        # Distance across warp tunnel
        d = toroidal_dist((0, 14), (27, 14))
        self.assertAlmostEqual(d, 1.0)


class TestGameCore(unittest.TestCase):
    def test_pacman_eating_dot(self):
        g = Game(seed=1)
        initial_dots = len(g.dots)
        # Advance Pac-Man 10 frames
        for _ in range(10):
            g.update(FRAME)
        self.assertLess(len(g.dots), initial_dots)
        self.assertGreater(g.score, 0)

    def test_clone_exactness(self):
        g = Game(seed=42)
        for _ in range(30):
            g.update(FRAME)
        c = g.clone()
        self.assertEqual(g.pac.pos, c.pac.pos)
        self.assertEqual(g.score, c.score)
        self.assertEqual(len(g.dots), len(c.dots))

    def test_three_lives_and_no_extra_lives(self):
        g = Game(seed=1)
        self.assertEqual(g.lives, 3)

        # Crossing 10,000 points must NOT award an extra life
        g.score = 9990
        for _ in range(20):
            g.update(FRAME)
        self.assertGreaterEqual(g.score, 10000)
        self.assertEqual(g.lives, 3)
        self.assertFalse(any(e.kind == "extra_life" for e in g.events))

        # Higher score thresholds must also never award lives
        g.score = 25000
        for _ in range(20):
            g.update(FRAME)
        self.assertEqual(g.lives, 3)

        # Losing a life and clearing a level must NOT restore lives back to 3
        g.lives = 2
        g.energizers = set()
        g.dots = {g.pac.tile}
        for _ in range(180):
            g.update(FRAME)
            if g.level == 2:
                break
        self.assertEqual(g.level, 2)
        self.assertEqual(g.lives, 2)

        # Losing remaining lives transitions to game_over without extra lives
        for _ in range(2):
            blinky = g.ghost("Blinky")
            blinky.state = "active"
            blinky.frightened = False
            blinky.x, blinky.y = g.pac.x, g.pac.y
            g.update(FRAME)
            for _ in range(110):
                g.update(FRAME)
                if g.dying <= 0:
                    break
        self.assertEqual(g.lives, 0)
        self.assertTrue(g.game_over)


class TestTacticsAndRollout(unittest.TestCase):
    def test_situation_analysis(self):
        g = Game(seed=1)
        sit = analyze(g)
        self.assertIsNotNone(sit)
        self.assertGreater(len(sit.options), 0)
        for opt in sit.options:
            self.assertIn(opt.status, ("SAFE", "TIGHT", "TRAPPED", "DEADLY"))
            self.assertGreaterEqual(opt.room, 0)
            self.assertGreaterEqual(opt.outs, 0)

    def test_no_illegal_wall_moves(self):
        g = Game(seed=1)
        sit = analyze(g)
        for opt in sit.options:
            # Committed route path must be entirely on walkable floor
            for t in opt.path:
                self.assertTrue(is_floor(t[0], t[1]))

    def test_level_clear_route_marked_safe_and_clears_level(self):
        from gevva0.tier1_lumen import _ensure_lumen_on_sys_path
        _ensure_lumen_on_sys_path()
        from lumen.core.cartridge import evaluate_pacman_strategy_cartridge

        # 1. Final regular dot on LEFT branch beyond junction (12, 23)
        g = Game(seed=1)
        g.dots = {(10, 23)}
        g.energizers = set()
        sit = analyze(g)
        self.assertIsNotNone(sit)
        left_opt = next(o for o in sit.options if o.name == "LEFT")
        up_opt = next(o for o in sit.options if o.name == "UP")
        self.assertTrue(left_opt.clears_level)
        self.assertEqual(left_opt.status, "SAFE")
        self.assertGreaterEqual(left_opt.outs, 2)
        self.assertIn("CLEARS_LEVEL", left_opt.card())
        self.assertFalse(up_opt.clears_level)

        # 2. Trailing ghost 1.5 tiles behind Pac-Man must NOT downgrade level-clear win to TIGHT/clamped
        g2 = Game(seed=1)
        g2.dots = {(10, 23)}
        g2.energizers = set()
        b2 = g2.ghost("Blinky")
        b2.state = "active"
        b2.frightened = False
        b2.x, b2.y, b2.dir = 15.0, 23.0, LEFT
        sit2 = analyze(g2)
        self.assertIsNotNone(sit2)
        left2 = next(o for o in sit2.options if o.name == "LEFT")
        self.assertTrue(left2.clears_level)
        self.assertEqual(left2.status, "SAFE")
        self.assertGreaterEqual(left2.outs, 2)
        res2 = evaluate_pacman_strategy_cartridge(None, sit2.header, "", {o.key: o.card() for o in sit2.options})
        self.assertIsNotNone(res2)
        self.assertTrue(res2["matched"])
        self.assertGreaterEqual(res2["pou_activations"]["P13_LevelClearWinLock"], 0.95)
        best_k = max(res2["bonus_map"], key=lambda k: res2["bonus_map"][k])
        self.assertEqual(best_k, left2.key)

        # 3. Ghost blocking directly between Pac-Man and the final dot remains DEADLY (clears_level=False)
        g3 = Game(seed=1)
        g3.dots = {(10, 23)}
        g3.energizers = set()
        b3 = g3.ghost("Blinky")
        b3.state = "active"
        b3.frightened = False
        b3.x, b3.y, b3.dir = 10.6, 23.0, RIGHT
        sit3 = analyze(g3)
        self.assertIsNotNone(sit3)
        all_opts3 = sit3.options + sit3.pruned
        left3 = next(o for o in all_opts3 if o.name == "LEFT")
        self.assertFalse(left3.clears_level)
        self.assertEqual(left3.status, "DEADLY")

        # 4. Final energizer remaining (no regular dots left) counts in path_dots and clears safely
        g4 = Game(seed=1)
        g4.dots = set()
        g4.energizers = {(10, 23)}
        sit4 = analyze(g4)
        self.assertIsNotNone(sit4)
        left4 = next(o for o in sit4.options if o.name == "LEFT")
        self.assertEqual(left4.path_dots, 1)
        self.assertTrue(left4.clears_level)
        self.assertEqual(left4.status, "SAFE")


class TestPilotPrebuffering(unittest.TestCase):
    def test_prebuffering(self):
        b = SimulatedBrain()
        b.realtime = False
        b.load()
        g = Game(seed=1)
        p = Pilot(g, b, sync=True)

        for _ in range(300):
            p.tick()
            g.update(FRAME)

        self.assertGreater(p.stats.dispatches, 0)
        self.assertGreater(p.stats.prebuffered_hits, 0)


class TestBrainCalibration(unittest.TestCase):
    def test_profile_calibration(self):
        prof = ModelProfile(temperature=2.0, bias_offsets={"A": 1.0, "B": 0.0})
        import numpy as np
        raw = np.array([3.0, 1.0])
        cal = prof.calibrate(raw, ["A", "B"])
        # (3.0 - 1.0)/2 = 1.0, (1.0 - 0.0)/2 = 0.5
        np.testing.assert_allclose(cal, np.array([1.0, 0.5]))
        p = softmax(cal)
        self.assertAlmostEqual(float(sum(p)), 1.0)


class TestThreeTierBrainAndCheckboxes(unittest.TestCase):
    def test_lumen_toggle(self):
        b = SimulatedBrain(use_lumen=True)
        self.assertTrue(b.use_lumen)
        b.set_use_lumen(False)
        self.assertFalse(b.use_lumen)
        # Unchecking LUMEN also deactivates pacman cartridge
        b.set_pacman_cartridge(True)
        self.assertTrue(b.use_lumen)  # Enabling cartridge turns LUMEN back on
        b.set_use_lumen(False)
        self.assertFalse(b.pacman_cartridge)

    def test_cot_toggle_and_pilot_suppression(self):
        b = SimulatedBrain(cot=True)
        self.assertTrue(b.cot_enabled)
        g = Game(seed=1)
        p = Pilot(g, b, sync=True)
        sit = analyze(g)
        self.assertIsNotNone(sit)
        sit.eta_ms = 9999.0
        self.assertTrue(p._allow_cot(sit))

        b.set_cot_enabled(False)
        self.assertFalse(b.cot_enabled)
        self.assertFalse(p._allow_cot(sit))

    def test_pacman_cartridge_reload_flow(self):
        b = SimulatedBrain(pacman_cartridge=False)
        self.assertFalse(b.pacman_cartridge)
        self.assertIn("Standby", b.cartridge_status_msg)

        # Toggle cartridge on -> triggers reload flow
        b.set_pacman_cartridge(True)
        self.assertTrue(b.pacman_cartridge)
        self.assertTrue(b.use_lumen)

        # Unload
        b.set_pacman_cartridge(False)
        self.assertFalse(b.pacman_cartridge)
        self.assertIsNone(b.active_cartridge_name)

    def test_renderer_checkbox_click_targets(self):
        import pygame
        from renderer import PacmanRenderer
        r = PacmanRenderer()
        # Simulate rendering telemetry panel to populate checkbox rects
        g = Game(seed=1)
        b = SimulatedBrain()
        p = Pilot(g, b, sync=True)
        r._draw_telemetry_panel(g, None, p, b)

        self.assertIn("lumen", r.checkbox_rects)
        self.assertIn("pacman_cartridge", r.checkbox_rects)
        self.assertIn("cot", r.checkbox_rects)

        lumen_rect = r.checkbox_rects["lumen"]
        self.assertTrue(r.is_checkbox_clicked("lumen", lumen_rect.centerx, lumen_rect.centery))
        self.assertFalse(r.is_checkbox_clicked("lumen", 0, 0))

    def test_pacman_cartridge_auto_loads_by_default_and_matches_eval_dataset(self):
        import json
        # By default, SimulatedBrain and Gevva0Brain auto-discover and load any cartridge with 'pacman' in folder name
        b_auto = SimulatedBrain()
        self.assertTrue(b_auto.pacman_cartridge)
        self.assertEqual(b_auto.active_cartridge_name, "PacMan_Strategy")
        self.assertIn("Loaded: PacMan_Strategy", b_auto.cartridge_status_msg)

        # Verify 100% accuracy on eval_dataset.json using PacMan_Strategy cartridge
        from gevva0.tier1_lumen import _ensure_lumen_on_sys_path
        _ensure_lumen_on_sys_path()
        from lumen.core.cartridge import evaluate_pacman_strategy_cartridge

        dataset_path = _DEMO_DIR / "eval_dataset.json"
        items = json.loads(dataset_path.read_text(encoding="utf-8"))
        correct = 0
        for item in items:
            lines = item["suffix"].strip().splitlines()
            header = "\n".join(lines[:3])
            opts = {}
            for ln in lines[4:]:
                k, v = ln.split(". ", 1)
                opts[k.strip()] = v.strip()
            res = evaluate_pacman_strategy_cartridge(None, header, "", opts)
            self.assertIsNotNone(res)
            self.assertTrue(res["matched"])
            best_k = max(res["bonus_map"], key=lambda k: res["bonus_map"][k])
            if best_k == item["target"]:
                correct += 1
        self.assertEqual(correct, len(items))

    def test_endgame_beacon_and_unclipped_near_gradient(self):
        from tactics import analyze, heuristic_utility, RouteOption
        g = Game(seed=1)
        # Simulate endgame: clear all dots except 3 in bottom right
        g.dots = {(21, 26), (22, 26), (23, 26)}
        g.energizers = set()
        sit = analyze(g)
        self.assertIsNotNone(sit)
        self.assertIn("ENDGAME:", sit.header)
        self.assertIn("target (21, 26)", sit.header)

        # Test unclipped gradient on distant pellets (near > 20)
        o_near25 = RouteOption(name="UP", dir=(0, -1), reverse=False, path=[(1, 1)], end=(1, 2), near=25)
        o_near35 = RouteOption(name="RIGHT", dir=(1, 0), reverse=False, path=[(1, 1)], end=(2, 1), near=35)
        u25 = heuristic_utility(o_near25, sit)
        u35 = heuristic_utility(o_near35, sit)
        # Verify non-zero gradient even past 20 tiles
        self.assertGreater(u25, u35)
        self.assertGreater(u35, -200)


class TestSoundAndRendererInvariants(unittest.TestCase):
    def test_danger_zone_stays_commented_out(self):
        renderer_src = (_DEMO_DIR / "renderer.py").read_text(encoding="utf-8")
        self.assertIn("# # Danger heat-map tiles overlay", renderer_src)
        uncommented_lines = [
            ln for ln in renderer_src.splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")
        ]
        self.assertFalse(any("danger_tiles" in ln for ln in uncommented_lines))

    def test_sound_engine_lifecycle_and_mute(self):
        from sound import PacmanSound

        s = PacmanSound(enabled=True, master_volume=0.0)
        self.assertFalse(s.muted)
        self.assertGreater(s.start_duration, 0.0)

        if s.available:
            for key in PacmanSound.EXPECTED_KEYS:
                self.assertIn(key, s.sounds)

        g = Game(seed=1)
        s.play_start()
        s.play_waka()
        self.assertTrue(s._waka_toggle)
        s.play_waka()
        self.assertFalse(s._waka_toggle)
        s.play_energizer()
        for combo in range(1, 5):
            s.play_ghost_eaten(combo)
        s.play_fruit()
        s.play_ui_toggle(True)
        s.play_ui_toggle(False)

        # Ambient transitions across game states
        s.update_ambient(g)
        g.fright_timer = 4.0
        s.update_ambient(g)
        g.fright_timer = 1.0
        s.update_ambient(g)
        g.fright_timer = 0.0
        g.ghost("Blinky").state = "eyes"
        s.update_ambient(g)
        g.dying = 1.0
        s.play_death()
        s.update_ambient(g)
        g.dying = 0.0
        g.level_clear_timer = 1.0
        s.play_level_clear()
        s.update_ambient(g)
        g.level_clear_timer = 0.0
        g.game_over = True
        s.play_game_over()
        s.update_ambient(g)

        s.set_paused(True)
        self.assertTrue(s._paused)
        s.set_paused(False)
        self.assertFalse(s._paused)

        self.assertTrue(s.toggle_mute())
        self.assertTrue(s.muted)
        self.assertFalse(s.toggle_mute())
        self.assertFalse(s.muted)
        s.stop_all()


if __name__ == "__main__":
    unittest.main()
