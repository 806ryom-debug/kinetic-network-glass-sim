# analysis/plots.py
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from config import AnalysisConfig
from analysis.metrics import AnalysisResult
from analysis.mechanics import MechanicalProperties


def plot_3d_network(
    ax: plt.Axes,
    pos: np.ndarray,
    species: np.ndarray,
    species_names: list[str],
    adj_list: np.ndarray,
    deg: np.ndarray,
    box_size: float,
    cfg: AnalysisConfig,
    crop_size: float = 1.0,
) -> None:
    """Fast 3D network rendering with dynamic coloring and sizing for N species."""
    view_box = min(crop_size, box_size)
    in_view = np.all((pos >= 0.0) & (pos < view_box), axis=1)
    view_indices = np.where(in_view)[0]

    for sp_id, name in enumerate(species_names):
        sp_in_view = in_view & (species == sp_id)
        if np.any(sp_in_view):
            color = cfg.species_colors[sp_id % len(cfg.species_colors)]
            size = cfg.species_sizes[sp_id % len(cfg.species_sizes)]
            ax.scatter(
                pos[sp_in_view, 0], pos[sp_in_view, 1], pos[sp_in_view, 2],
                c=color, s=size, alpha=0.88, edgecolors="k", linewidths=0.45,
                label=f"{name} (Type {sp_id})",
            )

    deg_int = deg.astype(int)
    segments = []
    max_draw_len = 0.45 * view_box
    for i in view_indices:
        p_i = pos[i]
        for j in adj_list[i, : deg_int[i]]:
            if i < j and in_view[j]:
                p_j = pos[j]
                if np.linalg.norm(p_i - p_j) < max_draw_len:
                    segments.append((p_i, p_j))

    if segments:
        line_coll = Line3DCollection(
            segments, colors="dimgray", alpha=0.35, linewidths=0.9
        )
        ax.add_collection3d(line_coll)

    title_suffix = f" [Crop {view_box:.1f}³]" if box_size > crop_size else ""
    ax.set_title(f"{cfg.title}{title_suffix}", fontsize=10, fontweight="bold")
    ax.set_xlim(0, view_box)
    ax.set_ylim(0, view_box)
    ax.set_zlim(0, view_box)
    ax.legend(fontsize=7.5, loc="upper right")


def plot_partial_rdfs(
    ax: plt.Axes, res: AnalysisResult, cfg: AnalysisConfig
) -> None:
    """Plot partial radial distribution functions g_ab(r)."""
    line_styles = ["-", "--", ":", "-."]
    for idx, ((a, b), rdf_vals) in enumerate(res.rdfs.items()):
        ls = "-" if a != b else line_styles[(idx % 3) + 1]
        lw = 1.8 if a != b else 1.4
        color = cfg.pair_colors[idx % len(cfg.pair_colors)]
        label = f"{res.species_names[a]}–{res.species_names[b]}"
        ax.plot(res.r_vals, rdf_vals, linestyle=ls, color=color, linewidth=lw, label=label)

    deg_str = ", ".join(f"{k}:{v:.2f}" for k, v in res.mean_degrees.items())
    ax.axhline(1.0, color="gray", linestyle=":", linewidth=1)
    ax.set_title(f"Partial RDF g(r) — Deg {deg_str}", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Distance r", fontsize=8.5)
    ax.set_ylabel("g(r)", fontsize=8.5)
    ax.set_xlim(0.0, cfg.rdf_r_max)
    ax.legend(fontsize=7.5)
    ax.grid(True, alpha=0.3)


def plot_bond_angles(
    ax: plt.Axes, res: AnalysisResult, cfg: AnalysisConfig
) -> None:
    """Plot bond angle distributions."""
    bins = np.linspace(0, 180, 37)
    for idx, ((end1, center, end2), ang_vals) in enumerate(sorted(res.angles.items())):
        if len(ang_vals) == 0:
            continue
        color = cfg.species_colors[idx % len(cfg.species_colors)]
        label = (
            f"{res.species_names[end1]}–{res.species_names[center]}–"
            f"{res.species_names[end2]} (n={len(ang_vals)})"
        )
        ax.hist(
            ang_vals, bins=bins, density=True, alpha=0.58,
            color=color, edgecolor="black", label=label,
        )

    ax.axvline(109.5, color="navy", linestyle="--", linewidth=1.0, alpha=0.7, label="Tetrahedral (109.5°)")
    ax.set_title("Bond Angle Distribution", fontsize=10, fontweight="bold")
    ax.set_xlabel("Angle (degrees)", fontsize=8.5)
    ax.set_ylabel("Probability Density", fontsize=8.5)
    ax.set_xlim(0, 180)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)


def plot_qn_distribution(
    ax: plt.Axes, res: AnalysisResult, cfg: AnalysisConfig
) -> None:
    """Plot Q^n (bridging coordination number) distributions for network-forming species as a bar chart."""
    if not res.qn_distributions:
        ax.text(0.5, 0.5, "No Network Formers Detected", ha="center", va="center")
        ax.set_title("Qⁿ Species Distribution", fontsize=10, fontweight="bold")
        return

    num_series = len(res.qn_distributions)
    bar_width = 0.75 / max(1, num_series)

    for idx, (sp_name, fractions) in enumerate(res.qn_distributions.items()):
        x = np.arange(len(fractions)) + (idx - (num_series - 1) / 2.0) * bar_width
        color = cfg.species_colors[idx % len(cfg.species_colors)]
        bars = ax.bar(
            x, fractions * 100.0, width=bar_width, color=color,
            edgecolor="black", alpha=0.85, label=sp_name,
        )
        for bar, frac in zip(bars, fractions):
            if frac >= 0.02:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + 1.2,
                    f"{frac * 100:.1f}%",
                    ha="center", va="bottom", fontsize=7,
                )

    max_q = max(len(v) for v in res.qn_distributions.values()) - 1
    ax.set_xticks(np.arange(max_q + 1))
    ax.set_xticklabels([f"$Q^{n}$" for n in range(max_q + 1)], fontsize=8.5)
    ax.set_ylim(0, 108)
    ax.set_title("Qⁿ Species Distribution (Bridging Coord.)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Bridging Neighbors n", fontsize=8.5)
    ax.set_ylabel("Population (%)", fontsize=8.5)
    if num_series > 1:
        ax.legend(fontsize=7.5)
    ax.grid(True, axis="y", alpha=0.3)


def plot_ring_statistics(
    ax: plt.Axes, res: AnalysisResult, cfg: AnalysisConfig
) -> None:
    """Plot medium-range order: shortest-cycle (ring size) distribution."""
    total_rings = np.sum(res.ring_counts)
    if total_rings > 0:
        ring_probs = (res.ring_counts / total_rings) * 100.0
    else:
        ring_probs = np.zeros_like(res.ring_counts)

    ax.bar(
        res.ring_sizes, ring_probs, width=0.72,
        color="teal", edgecolor="black", alpha=0.82,
    )
    ax.set_xticks(res.ring_sizes)
    ax.set_title("Ring Size Statistics (Medium-Range Order)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Ring Size (Nodes in Loop)", fontsize=8.5)
    ax.set_ylabel("Fraction of Rings (%)", fontsize=8.5)
    ax.grid(True, axis="y", alpha=0.3)


def plot_msd(
    ax: plt.Axes,
    steps: int,
    msd_total: np.ndarray,
    msd_core: np.ndarray,
    cfg: AnalysisConfig,
) -> None:
    """Plot mean squared displacement MSD(t)."""
    max_msd = np.nanmax(msd_total) * 1.15 if np.any(np.isfinite(msd_total)) else 1.0
    t_axis = np.arange(1, steps + 1)

    ax.plot(t_axis, msd_total, color=cfg.color, linewidth=2.2, label="System Mean MSD")
    ax.plot(
        t_axis, msd_core, color="gold", linestyle="--",
        linewidth=1.8, label="High-Coord Nodes",
    )
    ax.set_title(
        f"MSD(t) Arrest Plateau — Final: {msd_total[-1]:.4f}",
        fontsize=10, fontweight="bold",
    )
    ax.set_xlabel("Time Step t", fontsize=8.5)
    ax.set_ylabel(r"MSD $\langle |\Delta \mathbf{r}(t)|^2 \rangle$", fontsize=8.5)
    ax.set_ylim(0, max_msd)
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(True, alpha=0.3)


def plot_mechanics_sheet(
    mech: MechanicalProperties, cfg: AnalysisConfig, output_path: str
) -> None:
    stresses = np.nan_to_num(mech.stresses_zz, nan=0.0, posinf=0.0, neginf=0.0)
    youngs_e = float(np.nan_to_num(mech.youngs_modulus_e, nan=0.0, posinf=0.0, neginf=0.0))
    yield_s = float(np.nan_to_num(mech.yield_stress, nan=0.0, posinf=0.0, neginf=0.0))
    toughness = float(np.nan_to_num(mech.toughness, nan=0.0, posinf=0.0, neginf=0.0))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), constrained_layout=True)

    # Left panel: Radial expansion stress-strain response
    strains_pct = mech.strains * 100.0
    ax1.plot(
        strains_pct, stresses,
        "o-", color=cfg.color, linewidth=2.0, markersize=5, label="Emergent Radial Stress"
    )

    if youngs_e > 0.0 and len(mech.elastic_fit_strains) >= 2:
        ax1.plot(
            mech.elastic_fit_strains * 100.0,
            mech.elastic_fit_stresses,
            "--",
            color="navy",
            linewidth=2.0,
            label=f"Elastic Slope (E = {youngs_e:.3f})",
        )


    ax1.axvline(
        mech.yield_strain * 100.0, color="darkorange", linestyle=":", linewidth=1.4,
        label=f"Fracture Peak (σ = {yield_s:.3f})"
    )
    ax1.set_title("Emergent Radial Expansion Stress-Strain Curve", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Radial Expansion Strain ε (%)", fontsize=9.5)
    ax1.set_ylabel("Radial Expansion Stress σ_r", fontsize=9.5)
    ax1.legend(fontsize=8.5)
    ax1.grid(True, alpha=0.3)

    # Right panel: Summary of mechanical metrics
    labels = ["Elastic Mod. (E)", "Yield Stress", "Toughness (×10)"]
    values = [youngs_e, yield_s, toughness * 10.0]
    colors = ["forestgreen", "crimson", "steelblue"]

    max_val = max(values) if max(values) > 0 else 1.0
    bars = ax2.bar(labels, values, color=colors, width=0.52, edgecolor="black", alpha=0.85)
    for bar, val in zip(bars, values):
        text_y = min(max(val, 0.0), max_val) + max_val * 0.02
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            text_y,
            f"{val:.3f}",
            ha="center", va="bottom", fontsize=9.5, fontweight="bold"
        )
    ax2.set_ylim(0, max_val * 1.25)
    ax2.set_title(
        f"Strength & Fracture (Broken Bonds: {mech.broken_bond_fraction * 100:.1f}%)",
        fontsize=11, fontweight="bold"
    )
    ax2.set_ylabel("Simulation Units", fontsize=9.5)
    ax2.grid(True, axis="y", alpha=0.3)
    header_line = (cfg.suptitle or cfg.run_name).splitlines()[0]
    fig.suptitle(
        f"Emergent Mechanical Response — {header_line}",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=cfg.dpi)
    plt.close(fig)
    print(f"Saved mechanics sheet to '{output_path}'")
