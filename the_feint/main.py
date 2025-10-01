# the_feint/main.py
from __future__ import annotations
import time
import torch
from .engine import (
    make_grid,
    add_random_walls,
    add_initial_sources,
    AgentsRegistry,
    TickEngine,
)
from .agent import TransformerBrain
from .engine.agent_registry import TEAM_RUNNER, TEAM_HUNTER
from . import config

try:
    from .ui import Viewer
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False


def run_headless(engine: TickEngine):
    """Runs the simulation without a UI, printing progress to the console."""
    print("\nStarting headless simulation...")
    start_time = time.perf_counter()

    for tick in range(config.TICK_LIMIT):
        engine.run_tick()
        if (tick + 1) % 500 == 0:
            elapsed = time.perf_counter() - start_time
            tps = (tick + 1) / elapsed
            print(f"Tick: {tick + 1}/{config.TICK_LIMIT} | TPS: {tps:.2f}")

    end_time = time.perf_counter()
    print("\n--- Simulation Complete ---")
    print(f"Total duration: {end_time - start_time:.2f} seconds")

def run_viewer(grid: torch.Tensor, registry: AgentsRegistry, engine: TickEngine):
    """Initializes and runs the Pygame viewer for visualization."""
    print("\nStarting UI viewer...")
    if not PYGAME_AVAILABLE:
        print("Error: Pygame is not installed. Cannot run the viewer.")
        print("Please install it with: pip install pygame")
        return
    viewer = Viewer(grid, registry, engine)
    viewer.run()


def main():
    """
    Initializes and runs the simulation.
    This function sets up the world, agents, and brains, then starts
    either the headless simulation or the graphical viewer based on config.
    """
    print("--- The Feint: AI Simulation ---")
    print(f"Running on device: {config.TORCH_DEVICE}")
    print(f"Active sources per map: {config.NUM_SOURCES}")

    # 1. Initialize the World Environment
    grid = make_grid()
    add_random_walls(grid)
    
    # Place the initial set of sources and validate the outcome
    placed_sources = add_initial_sources(grid)
    if placed_sources == 0:
        print("FATAL ERROR: Could not place any initial sources on the map. Exiting.")
        return
    if placed_sources < config.NUM_SOURCES:
        print(
            f"Warning: Map too crowded. "
            f"Successfully placed only {placed_sources}/{config.NUM_SOURCES} sources."
        )

    # 2. Initialize Agent Registry and Brains
    registry = AgentsRegistry(capacity=2)
    runner_brain = TransformerBrain()
    hunter_brain = TransformerBrain()

    registry.spawn_agent(slot=0, team_id=TEAM_RUNNER, x=0, y=0, brain=runner_brain)
    registry.spawn_agent(slot=1, team_id=TEAM_HUNTER, x=0, y=0, brain=hunter_brain)
    
    # Start with agents 'dead' so they spawn correctly on the first tick
    registry.kill_agents(torch.tensor([0, 1], device=config.TORCH_DEVICE))

    # 3. Initialize the Simulation Engine
    engine = TickEngine(registry, grid)

    # 4. Run the simulation based on configuration
    if config.ENABLE_UI:
        run_viewer(grid, registry, engine)
    else:
        run_headless(engine)


if __name__ == "__main__":
    main()
