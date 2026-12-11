# run_analysis.py
import argparse
import sys
from config import DEFAULT_ANALYSIS_CONFIG, DEFAULT_SIM_CONFIG
from analysis.pipeline import find_latest_data_path, run_post_analysis_and_plot


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run post-simulation analysis and plotting.")
    parser.add_argument(
        "-n", "--name",
        type=str,
        default=None,
        help="Name of the experiment to analyze (automatically selects the latest .npz in results/ if omitted)",
    )
    parser.add_argument(
        "--mechanics",
        action="store_true",
        help="Also run compression test (mechanical property evaluation)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.name is not None:
        run_name = args.name
        target_path = DEFAULT_SIM_CONFIG.with_run_name(run_name).data_path
    else:
        latest_path = find_latest_data_path(DEFAULT_SIM_CONFIG.output_dir)
        if latest_path is None:
            print(f"Error: No analyzable .npz files found in '{DEFAULT_SIM_CONFIG.output_dir}/'.")
            sys.exit(1)
        target_path = latest_path
        run_name = latest_path.stem
        print(f"Automatically selected the latest simulation result: {target_path.name}")

    analysis_cfg = DEFAULT_ANALYSIS_CONFIG.with_run_name(
        run_name,
        run_mechanics=True if args.mechanics else None,
    )
    run_post_analysis_and_plot(target_path, analysis_cfg)
