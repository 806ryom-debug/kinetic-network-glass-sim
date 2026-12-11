# run_sim.py
import argparse
import time
from pathlib import Path
import numpy as np
from config import DEFAULT_ANALYSIS_CONFIG, DEFAULT_SIM_CONFIG, SimulationConfig
from engine import compute_species_counts, create_initial_dense_fluid, run_quench_simulation
from analysis.pipeline import run_post_analysis_and_plot

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run glass quench simulation.")
    parser.add_argument(
        "-n", "--name",
        type=str,
        default=DEFAULT_SIM_CONFIG.run_name,
        help=f"Experiment name (default: {DEFAULT_SIM_CONFIG.run_name})",
    )
    parser.add_argument(
        "-a", "--analyze",
        action="store_true",
        help="Run post-analysis and plotting immediately after simulation completes",
    )
    parser.add_argument(
        "--mechanics",
        action="store_true",
        help="(Use with --analyze) Also run mechanical testing",
    )
    return parser.parse_args()


def main(cfg: SimulationConfig = DEFAULT_SIM_CONFIG, progress_callback=None) -> Path:
    start_time = time.time()
    out_path = cfg.data_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    counts = compute_species_counts(cfg)
    breakdown = ", ".join(f"{name}:{cnt}" for name, cnt in zip(cfg.species_names, counts))
    print(f"=== Simulation Start [{cfg.run_name}] (N={cfg.n_particles} [{breakdown}], steps={cfg.steps}) ===")

    def init_cb(ratio: float, msg: str):
        if progress_callback:
            progress_callback(ratio * 0.15, msg)

    def sim_cb(ratio: float, msg: str):
        if progress_callback:
            progress_callback(0.15 + ratio * 0.83, msg)

    print("1. Generating initial dense fluid...")
    init_pos, init_unwrapped, species = create_initial_dense_fluid(
        cfg, progress_callback=init_cb
    )

    print("2. Running quench solver...")
    sim_data = run_quench_simulation(
        init_pos, init_unwrapped, species, cfg, progress_callback=sim_cb
    )

    if progress_callback:
        progress_callback(0.99, "Saving compressed results (.npz)...")

    np.savez_compressed(out_path, **sim_data)

    if progress_callback:
        progress_callback(1.0, "Done!")

    elapsed = time.time() - start_time
    print(f"=== Done in {elapsed:.2f}s | Saved raw data to '{out_path}' ===")
    return out_path

if __name__ == "__main__":
    args = parse_args()
    sim_cfg = DEFAULT_SIM_CONFIG.with_run_name(args.name)
    saved_path = main(sim_cfg)

    if args.analyze:
        print("\n=== Starting Post-Analysis ===")
        analysis_cfg = DEFAULT_ANALYSIS_CONFIG.with_run_name(
            args.name,
            run_mechanics=True if args.mechanics else None,
        )
        run_post_analysis_and_plot(saved_path, analysis_cfg)
