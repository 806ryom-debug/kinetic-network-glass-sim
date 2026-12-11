# engine.py
import numpy as np
from scipy.spatial import cKDTree
from config import SimulationConfig
from geometry import pbc_diff, wrap_positions
import kernels

__all__ = [
    "pbc_diff",
    "compute_species_counts",
    "create_species_array",
    "resolve_hard_sphere_collisions",
    "create_initial_dense_fluid",
    "run_quench_simulation",
]


def compute_species_counts(cfg: SimulationConfig) -> list[int]:
    """Compute particle counts for each species from fractions (adjusted to sum to n_particles)."""
    counts = []
    allocated = 0
    for frac in cfg.species_fractions[:-1]:
        c = int(round(cfg.n_particles * frac))
        counts.append(c)
        allocated += c
    counts.append(cfg.n_particles - allocated)
    return counts


def create_species_array(cfg: SimulationConfig) -> np.ndarray:
    """Generate an N-component species ID array (0, 1, ..., N-1)."""
    counts = compute_species_counts(cfg)
    species = np.empty(cfg.n_particles, dtype=np.int32)
    idx = 0
    for sp_id, count in enumerate(counts):
        species[idx : idx + count] = sp_id
        idx += count
    return species


def _get_search_radius(r_excl_table: np.ndarray, cfg: SimulationConfig) -> float:
    """Calculate the unified search radius for cKDTree (maximum of collision and bond capture ranges)."""
    max_excl = float(np.max(r_excl_table)) * cfg.skin_mult
    max_bind = float(np.max(cfg.r_bind_table))
    return max(max_excl, max_bind)


def resolve_hard_sphere_collisions(
    positions: np.ndarray,
    unwrapped_pos: np.ndarray,
    species: np.ndarray,
    effective_mass: np.ndarray,
    r_excl_table: np.ndarray,
    search_radius: float,
    box_size: float = 1.0,
    iterations: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract candidate pairs via cKDTree and iteratively resolve multi-component hard-sphere overlaps using @njit."""
    inv_mass = 1.0 / effective_mass

    for _ in range(iterations):
        positions = wrap_positions(positions, box_size)
        tree = cKDTree(positions, boxsize=box_size)
        near_pairs = tree.query_pairs(r=search_radius, output_type="ndarray")

        if len(near_pairs) == 0:
            break

        resolved = kernels.apply_collision_pairs_njit(
            positions,
            unwrapped_pos,
            species,
            inv_mass,
            near_pairs,
            r_excl_table,
            box_size,
        )
        if resolved == 0:
            break

    return positions, unwrapped_pos


def _update_bond_network(
    positions: np.ndarray,
    species: np.ndarray,
    adj_list: np.ndarray,
    degrees: np.ndarray,
    current_noise: float,
    search_radius: float,
    cfg: SimulationConfig,
) -> None:
    """Update the bond network (bond breaking via @njit, bond formation via cKDTree + @njit)."""
    thermal_ratio = current_noise / cfg.noise_init
    kernels.break_bonds_njit(
        positions,
        species,
        adj_list,
        degrees,
        cfg.r_break_table,
        cfg.p_break_table,
        thermal_ratio,
        cfg.box_size,
    )

    tree = cKDTree(positions, boxsize=cfg.box_size)
    near_pairs = tree.query_pairs(r=search_radius, output_type="ndarray")
    kernels.form_bonds_njit(
        positions,
        species,
        adj_list,
        degrees,
        near_pairs,
        cfg.max_bonds_table,
        cfg.r_bind_table,
        cfg.p_bind_table,
        cfg.box_size,
    )


def _compute_msd_metrics(
    sq_disp_history: np.ndarray, degrees: np.ndarray, steps: int, core_min_deg: int = 4
) -> tuple[np.ndarray, np.ndarray]:
    """Compute mean squared displacement (MSD) for all particles and high-degree core particles (deg >= core_min_deg)."""
    msd_total = np.mean(sq_disp_history, axis=1)
    core_mask = degrees >= core_min_deg
    if np.any(core_mask):
        msd_core = np.mean(sq_disp_history[:, core_mask], axis=1)
    else:
        msd_core = np.full(steps, np.nan)
    return msd_total, msd_core


def create_initial_dense_fluid(
    cfg: SimulationConfig,
    rng: np.random.Generator | None = None,
    progress_callback=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Prepare the multi-component initial dense fluid (expand alpha from 0.5 to 1.0 in 30 steps)."""
    if rng is None:
        rng = np.random.default_rng(cfg.seed)
    kernels.seed_numba(cfg.seed)

    species = create_species_array(cfg)
    positions = rng.random((cfg.n_particles, 3)) * cfg.box_size
    unwrapped = positions.copy()
    unit_masses = np.ones(cfg.n_particles, dtype=np.float64)

    base_r_excl_table = cfg.r_excl_table

    alphas = np.linspace(0.5, 1.0, 30)
    for idx, alpha in enumerate(alphas):
        scaled_r_excl_table = base_r_excl_table * float(alpha)
        search_radius = float(np.max(scaled_r_excl_table)) * cfg.skin_mult

        step_noise = rng.normal(0.0, 0.005, size=(cfg.n_particles, 3))
        positions = wrap_positions(positions + step_noise, cfg.box_size)
        unwrapped += step_noise

        positions, unwrapped = resolve_hard_sphere_collisions(
            positions,
            unwrapped,
            species,
            unit_masses,
            r_excl_table=scaled_r_excl_table,
            search_radius=search_radius,
            box_size=cfg.box_size,
            iterations=12,
        )

        if progress_callback is not None:
            ratio = (idx + 1) / len(alphas)
            progress_callback(ratio, f"1/2 Generating initial dense fluid... ({idx + 1}/{len(alphas)})")

    return positions, unwrapped, species



def run_quench_simulation(
    init_pos: np.ndarray,
    init_unwrapped: np.ndarray,
    species: np.ndarray,
    cfg: SimulationConfig,
    rng: np.random.Generator | None = None,
    progress_callback=None,
) -> dict[str, np.ndarray]:
    """Quench solver: supports N-component valence-limited networks."""
    kernels.seed_numba(cfg.seed)

    n_particles = len(init_pos)
    positions = wrap_positions(init_pos.copy(), cfg.box_size)
    unwrapped_pos = init_unwrapped.copy()
    base_unwrapped = unwrapped_pos.copy()

    adj_list = np.full((n_particles, cfg.max_bonds_global), -1, dtype=np.int32)
    degrees = np.zeros(n_particles, dtype=np.int32)
    sq_disp_history = np.empty((cfg.steps, n_particles), dtype=np.float64)

    r_excl_table = cfg.r_excl_table
    mass_gain_table = cfg.mass_gain_table
    attraction_beta_table = cfg.attraction_beta_table
    search_radius = _get_search_radius(r_excl_table, cfg)

    species_masks = [species == sp_id for sp_id in range(cfg.num_species)]
    core_min_deg = (
        cfg.core_min_degree
        if cfg.core_min_degree is not None
        else cfg.max_bonds_global
    )

    for t in range(1, cfg.steps + 1):
        progress = min(1.0, t / float(cfg.quench_steps))
        current_noise = cfg.noise_init * (1.0 - progress) + cfg.noise_final * progress
        effective_mass = 1.0 + mass_gain_table[species] * degrees

        # 1 & 2. Compute displacement and update positions (@njit)
        step_delta = kernels.compute_step_displacement_njit(
            positions,
            species,
            adj_list,
            degrees,
            effective_mass,
            current_noise,
            attraction_beta_table,
            cfg.box_size,
        )
        positions = wrap_positions(positions + step_delta, cfg.box_size)
        unwrapped_pos += step_delta

        # 3. Hard-sphere collision projection (cKDTree + @njit)
        positions, unwrapped_pos = resolve_hard_sphere_collisions(
            positions,
            unwrapped_pos,
            species,
            effective_mass,
            r_excl_table=r_excl_table,
            search_radius=search_radius,
            box_size=cfg.box_size,
            iterations=8,
        )

        # 4. Record mean squared displacement (MSD)
        disp_from_base = unwrapped_pos - base_unwrapped
        rel_disp = disp_from_base - np.mean(disp_from_base, axis=0)
        sq_disp_history[t - 1] = np.sum(rel_disp**2, axis=1)

       # 5. Update bond network (breaking and formation)
        _update_bond_network(
            positions,
            species,
            adj_list,
            degrees,
            current_noise,
            search_radius,
            cfg,
        )
        # Update progress bar
        if progress_callback is not None and (t % 10 == 0 or t == cfg.steps):
            ratio = t / float(cfg.steps)
            progress_callback(
                ratio,
                f"2/2 Running quench simulation... Step {t}/{cfg.steps} (T_noise={current_noise:.5f})",
            )

        # Progress log
        if t % cfg.log_interval == 0 or t == cfg.steps:
            deg_parts = [f"All:{np.mean(degrees):.2f}"]
            for name, mask in zip(cfg.species_names, species_masks):
                mean_deg = np.mean(degrees[mask]) if np.any(mask) else 0.0
                deg_parts.append(f"{name}:{mean_deg:.2f}")
            print(
                f"[Step {t:4d}/{cfg.steps}] T_noise={current_noise:.5f} | "
                f"Deg({'/'.join(deg_parts)})"
            )

    msd_total, msd_core = _compute_msd_metrics(
        sq_disp_history, degrees, cfg.steps, core_min_deg=core_min_deg
    )

    return {
        # --- Experiment Metadata & Basic Conditions ---
        "run_name": np.array(cfg.run_name),
        "n_particles": np.array(cfg.n_particles),
        "box_size": np.array(cfg.box_size),
        "steps": np.array(cfg.steps),
        "quench_steps": np.array(cfg.quench_steps),
        "seed": np.array(cfg.seed),
        "skin_mult": np.array(cfg.skin_mult),
        "noise_init": np.array(cfg.noise_init),
        "noise_final": np.array(cfg.noise_final),
        # --- Particle, Composition & Network States ---
        "init_positions": init_pos,
        "final_positions": positions,
        "species": species,
        "species_names": np.array(cfg.species_names),
        "species_fractions": np.array(cfg.species_fractions),
        "adj_list": adj_list,
        "degrees": degrees.astype(float),
        "msd_total": msd_total,
        "msd_core": msd_core,
        # --- Interaction Tables ---
        "max_bonds_table": cfg.max_bonds_table,
        "mass_gain_table": mass_gain_table,
        "r_excl_table": r_excl_table,
        "r_bind_table": cfg.r_bind_table,
        "r_break_table": cfg.r_break_table,
        "p_bind_table": cfg.p_bind_table,
        "p_break_table": cfg.p_break_table,
        "attraction_beta_table": attraction_beta_table,
        "core_min_degree": np.array(-1 if cfg.core_min_degree is None else cfg.core_min_degree),

    }
