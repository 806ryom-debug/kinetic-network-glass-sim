# analysis/pipeline.py
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from config import AnalysisConfig, DEFAULT_ANALYSIS_CONFIG, DEFAULT_SIM_CONFIG
from analysis.metrics import AnalysisResult, run_all_metrics
from analysis.mechanics import run_emergent_compression_test
from analysis.plots import (
    plot_3d_network,
    plot_partial_rdfs,
    plot_bond_angles,
    plot_qn_distribution,
    plot_ring_statistics,
    plot_msd,
    plot_mechanics_sheet,
)
from dataclasses import replace

def find_latest_data_path(output_dir: str = "results") -> Path | None:
    """Return the path of the most recently modified .npz file in output_dir."""
    out_path = Path(output_dir)
    if not out_path.exists():
        return None
    npz_files = list(out_path.glob("*.npz"))
    if not npz_files:
        return None
    return max(npz_files, key=lambda p: p.stat().st_mtime)


def load_simulation_data(data_path: str | Path) -> dict:
    """Load an .npz file and return its contents as a dictionary."""
    raw = np.load(data_path)
    data = {k: raw[k] for k in raw.files}
    data["species_names"] = [str(s) for s in data["species_names"]]
    if "run_name" in data:
        data["run_name"] = str(data["run_name"])
    else:
        data["run_name"] = Path(data_path).stem
    return data


def _resolve_plot_titles(data: dict, cfg: AnalysisConfig) -> AnalysisConfig:
    """Auto-generate unspecified (None) title / suptitle from simulation data."""
    run_label = data.get("run_name", cfg.run_name)
    sp_names = data["species_names"]
    sp_slash = " / ".join(sp_names)
    sp_hyphen = "-".join(sp_names)

    n_particles = len(data["final_positions"])
    box_size = float(data["box_size"])
    steps = int(data["steps"])

    if "quench_steps" in data and "noise_init" in data and "noise_final" in data:
        q_steps = int(data["quench_steps"])
        n_init = float(data["noise_init"])
        n_final = float(data["noise_final"])
        cond_str = (
            f"N={n_particles}, L={box_size:.2f}, "
            f"Steps={steps} (Quench={q_steps}, T:{n_init:g}→{n_final:g})"
        )
    else:
        cond_str = f"N={n_particles}, L={box_size:.2f}, Steps={steps}"

    auto_title = cfg.title or f"3D Network Structure: {sp_slash}"
    auto_suptitle = cfg.suptitle or f"{run_label}  [{sp_hyphen}]\n({cond_str})"
    return replace(cfg, title=auto_title, suptitle=auto_suptitle)



def _print_summary(res: AnalysisResult) -> None:
    """Print formatted key scalar metrics of the analysis results to the console."""
    deg_str = ", ".join(f"{k}: {v:.2f}" for k, v in res.mean_degrees.items())
    print("-" * 55)
    print(f"  Mean Coordination : {deg_str}")
    print(f"  Porosity (Void)   : {res.porosity * 100:.2f}%")
    print(f"  Largest Cluster   : {res.largest_cluster_fraction * 100:.2f}%")
    for sp_name, q_fracs in res.qn_distributions.items():
        q_str = " | ".join(f"Q^{i}:{f*100:.1f}%" for i, f in enumerate(q_fracs))
        print(f"  Q^n ({sp_name})        : {q_str}")
    print("-" * 55)


def run_post_analysis_and_plot(
    data_path: str | Path,
    cfg: AnalysisConfig,
    show: bool = True,
) -> AnalysisResult:
    print(f"Loading data from '{data_path}'...")
    data = load_simulation_data(data_path)
    cfg = _resolve_plot_titles(data, cfg) 

    pos = data["final_positions"]
    species = data["species"]
    species_names = data["species_names"]
    adj_list = data["adj_list"]
    deg = data["degrees"]
    r_excl_table = data["r_excl_table"]
    msd_total = data["msd_total"]
    msd_core = data["msd_core"]
    box_size = float(data["box_size"])
    steps = int(data["steps"])

    print("Running post-analysis (RDFs, Angles, Qn, Rings, Porosity, Connectivity)...")
    res = run_all_metrics(
        positions=pos,
        species=species,
        species_names=species_names,
        adj_list=adj_list,
        degrees=deg,
        r_excl_table=r_excl_table,
        box_size=box_size,
        rdf_bins=cfg.rdf_bins,
        rdf_r_max=cfg.rdf_r_max,
        max_ring_size=12,
    )
    _print_summary(res)

    print("Rendering 6-panel analysis dashboard...")
    fig = plt.figure(figsize=(16.5, 9.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.1, 1.0, 1.0])

    # Top row: [0,0] 3D Structure
    ax_3d = fig.add_subplot(gs[0, 0], projection="3d")
    plot_3d_network(
        ax_3d, pos, species, species_names, adj_list, deg, box_size, cfg, crop_size=1.0
    )

    ax_rdf = fig.add_subplot(gs[0, 1])
    plot_partial_rdfs(ax_rdf, res, cfg)

    ax_ang = fig.add_subplot(gs[0, 2])
    plot_bond_angles(ax_ang, res, cfg)

    # Bottom row: [1,0] Q^n Distribution
    ax_qn = fig.add_subplot(gs[1, 0])
    plot_qn_distribution(ax_qn, res, cfg)

    ax_ring = fig.add_subplot(gs[1, 1])
    plot_ring_statistics(ax_ring, res, cfg)

    ax_msd = fig.add_subplot(gs[1, 2])
    plot_msd(ax_msd, steps, msd_total, msd_core, cfg)

    full_title = (
        f"{cfg.suptitle}\n"
        f"[Porosity: {res.porosity * 100:.1f}%  |  "
        f"Largest Cluster: {res.largest_cluster_fraction * 100:.1f}%]"
    )
    fig.suptitle(full_title, fontsize=13.5, fontweight="bold")

    cfg.image_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(cfg.image_path, dpi=cfg.dpi, bbox_inches="tight")
    print(f"Saved plot to '{cfg.image_path}'")

    # --- Evaluate mechanical properties on a separate sheet ---
    if cfg.run_mechanics:
        print("Evaluating emergent mechanical response (Plate Compression)...")
        mech = run_emergent_compression_test(
            final_positions=pos,
            species=species,
            adj_list=adj_list,
            degrees=deg,
            r_excl_table=r_excl_table,
            box_size=box_size,
            seed=int(data["seed"]),
            skin_mult=float(data["skin_mult"]),
            noise_final=float(data["noise_final"]),
            mass_gain_table=data["mass_gain_table"],
            attraction_beta_table=data["attraction_beta_table"],
            r_break_table=data["r_break_table"],
            p_break_table=data["p_break_table"],
        )
        print(
            f"  Emergent Mechanics: E={mech.youngs_modulus_e:.4f} | "
            f"Yield σ={mech.yield_stress:.4f} (at ε={mech.yield_strain*100:.1f}%) | "
            f"Toughness={mech.toughness:.5f} | Broken Bonds={mech.broken_bond_fraction*100:.1f}%"
        )
        plot_mechanics_sheet(mech, cfg, str(cfg.mechanics_image_path))

    if show:
        plt.show()
    else:
        plt.close(fig)

    return res


if __name__ == "__main__":
    latest = find_latest_data_path(DEFAULT_SIM_CONFIG.output_dir)
    target = latest if latest is not None else DEFAULT_SIM_CONFIG.data_path
    run_post_analysis_and_plot(target, DEFAULT_ANALYSIS_CONFIG)
