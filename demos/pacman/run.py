"""
Arcade Pac-Man Showcase Runner: Gevva0 Calibrated Decision Gateway on Gemma 4 26B MoE.

Usage:
    uv run python demos/pacman/run.py             # Full real-time Gevva0 Decision Gateway (GPU)
    uv run python demos/pacman/run.py --simulate  # Neural simulation mode (no GPU required)
    uv run python demos/pacman/run.py --fps 60    # Locked 60 FPS arcade loop
    uv run python demos/pacman/run.py --fullscreen # Fullscreen cabinet presentation
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pygame

# Add project root and demo directory to sys.path
_DEMO_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _DEMO_DIR.parents[1]
sys.path.insert(0, str(_PROJECT_ROOT / "src"))
sys.path.insert(0, str(_DEMO_DIR))

from game import Game, FRAME
from pilot import Pilot
from renderer import PacmanRenderer
from sound import PacmanSound


def main():
    parser = argparse.ArgumentParser(description="Gevva0 Arcade Pac-Man Showcase")
    parser.add_argument("--simulate", action="store_true", help="Run with simulated neural gateway (no GPU required)")
    parser.add_argument("--fps", type=int, default=60, help="Target display framerate (default: 60)")
    parser.add_argument("--fullscreen", action="store_true", help="Launch in fullscreen mode")
    parser.add_argument("--lumen", action="store_true", default=True, help="Enable LUMEN Tier 1 Invariant Fusion")
    parser.add_argument("--no-lumen", action="store_false", dest="lumen", help="Disable LUMEN Tier 1 Invariant Fusion")
    parser.add_argument("--pacman-cartridge", action="store_true", default=True, help="Auto-load LUMEN domain cartridge matching 'pacman' (default: True)")
    parser.add_argument("--no-pacman-cartridge", action="store_false", dest="pacman_cartridge", help="Disable auto-loading LUMEN pacman cartridge")
    parser.add_argument("--cot", action="store_true", default=True, help="Enable bounded CoT verification on low confidence")
    parser.add_argument("--no-cot", action="store_false", dest="cot", help="Disable Tier 2 CoT verification")
    parser.add_argument("--cot-threshold", type=float, default=None, help="Override CoT gate threshold (default from profile)")
    parser.add_argument("--temperature", type=float, default=None, help="Override Platt temperature T (default from profile)")
    parser.add_argument("--seed", type=int, default=1, help="RNG seed for ghost frightened behaviors")
    parser.add_argument("--speed", type=float, default=1.0, help="Game speed multiplier")
    parser.add_argument("--mute", "--no-sound", action="store_true", dest="mute", help="Start with sound effects muted")
    args = parser.parse_args()

    # 1. Initialize Renderer & Sound Engine
    renderer = PacmanRenderer(fullscreen=args.fullscreen)
    sound = PacmanSound(enabled=not args.mute)
    renderer.sound_muted = sound.muted

    print("\n=======================================================")
    print("   GEVVA0 CALIBRATED DECISION GATEWAY: PAC-MAN V2      ")
    print("   3-TIER CASCADE: TIER 0 -> TIER 1 (LUMEN) -> TIER 2  ")
    print("=======================================================")
    print(f"Mode: {'SIMULATION' if args.simulate else 'GPU REAL INFERENCE'}")
    print(f"Initial Config: LUMEN={'ON' if args.lumen else 'OFF'} | "
          f"PACMAN Cartridge={'ON' if args.pacman_cartridge else 'OFF'} | "
          f"CoT Escalation={'ON' if args.cot else 'OFF'}")

    # 2. Initialize Decision Brain & Load Model FIRST before gameplay
    if args.simulate:
        from brain import SimulatedBrain
        brain = SimulatedBrain(
            latency_ms=(22.0, 34.0),
            seed=args.seed,
            use_lumen=args.lumen,
            pacman_cartridge=args.pacman_cartridge,
            cot=args.cot,
        )
        model_desc = "Neural Simulation Mode (3-Tier Heuristic Stand-in)"
    else:
        from brain import Gevva0Brain
        brain = Gevva0Brain(
            cot=args.cot,
            cot_threshold=args.cot_threshold,
            temperature=args.temperature,
            use_lumen=args.lumen,
            pacman_cartridge=args.pacman_cartridge,
        )
        model_desc = f"{brain.model_name} on CUDA0"

    renderer.render_loading(
        f"Loading Decision Model: {brain.name}...",
        detail=model_desc
    )
    pygame.event.pump()

    # Start asynchronous background loader
    brain.load_async()

    # Animated loading screen while model weights & KV prefix sequence 0 are loaded
    clock = pygame.time.Clock()
    while not brain.ready:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                sound.stop_all()
                brain.shutdown()
                pygame.quit()
                return

        detail_txt = (
            f"Pinning Rulebook Prefix into KV Sequence 0 & Preparing Invariants..."
            if not getattr(brain, "error", None)
            else f"Error: {brain.error}"
        )
        renderer.render_loading(
            f"Loading Decision Model: {brain.name}...",
            detail=detail_txt
        )
        clock.tick(30)

    print("[Gevva0 Pac-Man] Decision model fully loaded and ready! Starting game...\n")
    print("Arcade Controls: SPACE: Pause | R: Reset | M: Mute | 1/L: LUMEN | 2/P: Cartridge | 3/C: CoT | ESC: Exit\n")

    # 3. Initialize Game Core & Pilot (Only after model is loaded and ready)
    def new_game(seed: int) -> tuple[Game, Pilot, int]:
        g = Game(seed=seed, lives=3, speed_scale=args.speed)
        p = Pilot(g, brain, sync=False)
        sound.reset()
        if sound.available and not sound.muted:
            g.ready = sound.start_duration
            sound.play_start()
        return g, p, 0

    game, pilot, last_event_idx = new_game(args.seed)

    paused = False
    running = True

    # Checkbox Toggle Handlers
    def toggle_lumen():
        new_val = not brain.use_lumen
        brain.set_use_lumen(new_val)
        sound.play_ui_toggle(new_val)
        print(f"[UI] LUMEN Tier 1 Invariant Fusion toggled: {'ENABLED' if new_val else 'DISABLED'}")

    def toggle_pacman_cartridge():
        nonlocal paused, game, pilot
        new_val = not brain.pacman_cartridge
        sound.play_ui_toggle(new_val)
        if new_val:
            # 1. Pause the game
            paused = True
            sound.set_paused(True)

            # 2. Render reloading screen
            renderer.render_reloading_cartridge(
                "RELOADING LUMEN + PACMAN CARTRIDGE",
                detail="Scanning cartridge folders & reloading invariants..."
            )
            pygame.event.pump()

            # 3. Reload cartridge & reset pilot buffer
            brain.set_pacman_cartridge(True)
            pilot.reset()
            time.sleep(0.4)

            # 4. Start the game
            paused = False
            sound.set_paused(False)
            print(f"[UI] LUMEN + PACMAN Cartridge reload complete. Status: {brain.cartridge_status_msg}. Starting game...")
        else:
            brain.set_pacman_cartridge(False)
            pilot.reset()
            print("[UI] LUMEN + PACMAN Cartridge unloaded.")

    def toggle_cot():
        new_val = not brain.cot_enabled
        brain.set_cot_enabled(new_val)
        sound.play_ui_toggle(new_val)
        print(f"[UI] Tier 2 CoT Escalation toggled: {'ENABLED' if new_val else 'DISABLED'}")

    # Main Arcade Loop (Locked 60 FPS)
    while running:
        dt = clock.tick(args.fps) / 1000.0

        # Handle user input events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = event.pos
                if renderer.is_checkbox_clicked("lumen", mx, my):
                    toggle_lumen()
                elif renderer.is_checkbox_clicked("pacman_cartridge", mx, my):
                    toggle_pacman_cartridge()
                elif renderer.is_checkbox_clicked("cot", mx, my):
                    toggle_cot()
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                    sound.set_paused(paused)
                elif event.key == pygame.K_m:
                    renderer.sound_muted = sound.toggle_mute()
                    print(f"[UI] Sound FX: {'MUTED' if sound.muted else 'ON'}")
                elif event.key == pygame.K_r:
                    game, pilot, last_event_idx = new_game(int(time.time()))
                    if paused:
                        paused = False
                        sound.set_paused(False)
                elif event.key in (pygame.K_l, pygame.K_1):
                    toggle_lumen()
                elif event.key in (pygame.K_p, pygame.K_2):
                    toggle_pacman_cartridge()
                elif event.key in (pygame.K_c, pygame.K_3):
                    toggle_cot()
                elif event.key in (pygame.K_UP, pygame.K_w):
                    game.set_pac_direction((0, -1))
                elif event.key in (pygame.K_LEFT, pygame.K_a):
                    game.set_pac_direction((-1, 0))
                elif event.key in (pygame.K_DOWN, pygame.K_s):
                    game.set_pac_direction((0, 1))
                elif event.key in (pygame.K_RIGHT, pygame.K_d):
                    game.set_pac_direction((1, 0))

        if not paused:
            # Step pilot: checks waypoint arrivals, polls decisions, and dispatches upcoming junctions
            if brain.ready:
                pilot.tick()

            prev_dots = len(game.dots)
            prev_level = game.level

            # Step continuous physics
            game.update(dt)

            # Process new game events for sound FX and visual particle sparks
            new_events = game.events[last_event_idx:]
            last_event_idx = len(game.events)
            terminal_event = False
            px = renderer.MAZE_ORIGIN_X + game.pac.x * renderer.TILE_SIZE + renderer.TILE_SIZE // 2
            py = renderer.MAZE_ORIGIN_Y + game.pac.y * renderer.TILE_SIZE + renderer.TILE_SIZE // 2

            for ev in new_events:
                if ev.kind == "energizer":
                    sound.play_energizer()
                    renderer.emit_sparkles(px, py, renderer.PALETTE["neon_yellow"], count=10)
                elif ev.kind == "ghost_eaten":
                    sound.play_ghost_eaten(game.ghosts_eaten_this_energizer)
                    renderer.emit_sparkles(px, py, (40, 240, 120), count=15)
                    renderer.trigger_flash((40, 240, 120), max_alpha=20.0)
                elif ev.kind == "fruit":
                    sound.play_fruit()
                    renderer.emit_sparkles(px, py, renderer.PALETTE["text_gold"], count=12)
                elif ev.kind == "death":
                    sound.play_death()
                    renderer.trigger_flash((255, 40, 40), max_alpha=35.0)
                    terminal_event = True
                elif ev.kind == "level_clear":
                    sound.play_level_clear()
                    renderer.emit_sparkles(px, py, renderer.PALETTE["neon_cyan"], count=18)
                    terminal_event = True
                elif ev.kind == "game_over":
                    sound.play_game_over()
                    terminal_event = True

            if len(game.dots) < prev_dots and game.level == prev_level and not terminal_event:
                sound.play_waka()

            sound.update_ambient(game)

        # Render display
        renderer.render(game, pilot.situation, pilot, brain, dt)

    sound.stop_all()
    brain.shutdown()
    pygame.quit()


if __name__ == "__main__":
    main()
