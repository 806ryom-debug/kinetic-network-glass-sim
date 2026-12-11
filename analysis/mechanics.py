# analysis/mechanics.py
from dataclasses import dataclass
import numpy as np
from numba import njit
from scipy.spatial import cKDTree
from geometry import pbc_delta_1d, wrap_1d, wrap_positions
import kernels


@dataclass(frozen=True)
class MechanicalProperties:
    youngs_modulus_e: float      # Apparent elastic modulus in the initial linear regime (expansion stiffness)
    yield_stress: float          # Maximum radial tensile stress (yield/fracture strength)
    yield_strain: float          # Expansion strain at yield
    toughness: float             # Absorbed energy up to fracture (area under the stress-strain curve)
    broken_bond_fraction: float  # Fraction of bonds broken during the expansion test
    strains: np.ndarray          # Expansion strain array [0, ..., max_strain]
    stresses_zz: np.ndarray      # Net tensile/expansion stress at each strain (field name kept for compatibility)
    particle_stress: np.ndarray  # Cumulative stress on each particle in the final state (for force-chain visualization)
    elastic_fit_strains: np.ndarray   # x-coordinates (strain) for plotting the elastic fit line
    elastic_fit_stresses: np.ndarray  # y-coordinates (stress) for plotting the elastic fit line

@njit(cache=True)
def _step_balloon_displacement_njit(
    positions: np.ndarray,
    species: np.ndarray,
    adj_list: np.ndarray,
    degrees: np.ndarray,
    effective_mass: np.ndarray,
    noise_temp: float,
    attraction_beta_table: np.ndarray,
    box_size: float,
    center_x: float,
    center_y: float,
    center_z: float,
    balloon_radius: float,
    r_excl_table: np.ndarray,
    balloon_stiffness: float,
    particle_impulse: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """
   Compute displacement from "bond attraction + balloon expansion force + thermal fluctuations" under 3D PBC,and simultaneously return:
      1) total_balloon_force_r: Total radial repulsive force exerted by the balloon membrane on particles
      2) total_excess_stretch: Total excess tensile energy of all bonds stretched beyond equilibrium length (r_excl)
    """
    n_particles = len(degrees)
    disp = np.zeros((n_particles, 3), dtype=np.float64)
    total_balloon_force_r = 0.0
    total_excess_stretch = 0.0

    for i in range(n_particles):
        deg = degrees[i]
        inv_m = 1.0 / effective_mass[i]
        inv_sqrt_m = np.sqrt(inv_m)
        sp_i = species[i]
        px, py, pz = positions[i, 0], positions[i, 1], positions[i, 2]

        # 1. Restoring force from the bond network & accumulation of excess tensile energy
        fx, fy, fz = 0.0, 0.0, 0.0
        if deg > 0:
            sum_x, sum_y, sum_z = 0.0, 0.0, 0.0
            for idx in range(deg):
                j = adj_list[i, idx]
                sp_j = species[j]
                beta = attraction_beta_table[sp_i, sp_j]
                dx = pbc_delta_1d(positions[j, 0] - px, box_size)
                dy = pbc_delta_1d(positions[j, 1] - py, box_size)
                dz = pbc_delta_1d(positions[j, 2] - pz, box_size)

                sum_x += beta * dx
                sum_y += beta * dy
                sum_z += beta * dz

                # Accumulate only "excess stretch" beyond equilibrium distance r_excl for undirected pairs (i < j)
                # (prevents negative cancellation due to distant initial residual stress relaxation)
                if i < j:
                    dist = np.sqrt(dx * dx + dy * dy + dz * dz)
                    r_eq = r_excl_table[sp_i, sp_j]
                    stretch = dist - r_eq
                    if stretch > 0.0:
                        excess_energy = beta * (stretch * stretch)
                        total_excess_stretch += excess_energy
                        particle_impulse[i] += excess_energy
                        particle_impulse[j] += excess_energy

            scale = inv_m / deg
            fx = sum_x * scale
            fy = sum_y * scale
            fz = sum_z * scale

        # 2. Outward expansion force from the central balloon (elastic spherical membrane)
        r_particle = 0.5 * r_excl_table[sp_i, sp_i]
        target_r = balloon_radius + r_particle

        rx = pbc_delta_1d(px - center_x, box_size)
        ry = pbc_delta_1d(py - center_y, box_size)
        rz = pbc_delta_1d(pz - center_z, box_size)
        dist_center = np.sqrt(rx * rx + ry * ry + rz * rz)

        if dist_center < target_r:
            penetration = target_r - dist_center
            if dist_center < 1e-12:
                ux = np.random.normal(0.0, 1.0)
                uy = np.random.normal(0.0, 1.0)
                uz = np.random.normal(0.0, 1.0)
                norm = np.sqrt(ux * ux + uy * uy + uz * uz)
                ux /= norm
                uy /= norm
                uz /= norm
            else:
                inv_dc = 1.0 / dist_center
                ux = rx * inv_dc
                uy = ry * inv_dc
                uz = rz * inv_dc

            f_rad = balloon_stiffness * penetration
            fx += (f_rad * inv_m) * ux
            fy += (f_rad * inv_m) * uy
            fz += (f_rad * inv_m) * uz

            total_balloon_force_r += f_rad
            particle_impulse[i] += f_rad

        # 3. Thermal fluctuations
        noise_scale = noise_temp * inv_sqrt_m
        disp[i, 0] = fx + np.random.normal(0.0, noise_scale)
        disp[i, 1] = fy + np.random.normal(0.0, noise_scale)
        disp[i, 2] = fz + np.random.normal(0.0, noise_scale)

    return disp, total_balloon_force_r, total_excess_stretch


@njit(cache=True)
def _resolve_particle_collisions_njit(
    positions: np.ndarray,
    species: np.ndarray,
    inv_mass: np.ndarray,
    pairs: np.ndarray,
    r_excl_table: np.ndarray,
    box_size: float,
) -> int:
    """Hard-sphere collision projection between particles (3D PBC)."""
    resolved_count = 0
    for k in range(pairs.shape[0]):
        i = pairs[k, 0]
        j = pairs[k, 1]

        r_excl = r_excl_table[species[i], species[j]]
        if r_excl <= 0.0:
            continue

        dx = pbc_delta_1d(positions[i, 0] - positions[j, 0], box_size)
        dy = pbc_delta_1d(positions[i, 1] - positions[j, 1], box_size)
        dz = pbc_delta_1d(positions[i, 2] - positions[j, 2], box_size)
        dist = np.sqrt(dx * dx + dy * dy + dz * dz)

        if dist >= r_excl or dist < 1e-12:
            continue

        resolved_count += 1
        inv_d = 1.0 / dist
        ux, uy, uz = dx * inv_d, dy * inv_d, dz * inv_d

        overlap = r_excl - dist
        w_i = inv_mass[i]
        w_j = inv_mass[j]
        w_sum = w_i + w_j

        factor_i = overlap * (w_i / w_sum)
        factor_j = overlap * (w_j / w_sum)

        positions[i, 0] = wrap_1d(positions[i, 0] + ux * factor_i, box_size)
        positions[i, 1] = wrap_1d(positions[i, 1] + uy * factor_i, box_size)
        positions[i, 2] = wrap_1d(positions[i, 2] + uz * factor_i, box_size)

        positions[j, 0] = wrap_1d(positions[j, 0] - ux * factor_j, box_size)
        positions[j, 1] = wrap_1d(positions[j, 1] - uy * factor_j, box_size)
        positions[j, 2] = wrap_1d(positions[j, 2] - uz * factor_j, box_size)

    return resolved_count


def run_emergent_compression_test(
    final_positions: np.ndarray,
    species: np.ndarray,
    adj_list: np.ndarray,
    degrees: np.ndarray,
    r_excl_table: np.ndarray,
    box_size: float,
    seed: int,
    skin_mult: float,
    noise_final: float,
    mass_gain_table: np.ndarray,
    attraction_beta_table: np.ndarray,
    r_break_table: np.ndarray,
    p_break_table: np.ndarray,
    max_strain: float = 0.35,
    n_strain_steps: int = 35,
    relax_substeps: int = 24,
    pre_relax_steps: int = 50,
    allow_bond_breaking: bool = True,
) -> MechanicalProperties:
    """
    Central balloon expansion test (excess tensile energy accumulation + initial void radius optimization):
    1) Expand a spherical radius R(eps) from the center to push the network radially outward from within
    2) Set initial radius r0 near the closest particle to eliminate zero-load lag (idle expansion) from eps=0
    3) Sum balloon expansion stress and total excess bond tensile energy to continuously measure post-fracture toughness
    """
    kernels.seed_numba(seed)

    pos = wrap_positions(final_positions.copy(), box_size)
    adj = adj_list.copy()
    deg = degrees.astype(np.int32).copy()
    n_particles = len(pos)

    center = np.array([0.5 * box_size, 0.5 * box_size, 0.5 * box_size], dtype=np.float64)
    max_r_excl = float(np.max(r_excl_table)) * skin_mult
    radii_p = 0.5 * r_excl_table[species, species]

    max_beta = float(np.max(attraction_beta_table))
    balloon_stiffness = max(max_beta * 2.5, 0.5)

    # --- 1. Pre-relaxation ---
    dummy_impulse = np.zeros(n_particles, dtype=np.float64)
    for _ in range(pre_relax_steps):
        eff_m = 1.0 + mass_gain_table[species] * deg
        disp, _, _ = _step_balloon_displacement_njit(
            pos, species, adj, deg, eff_m, noise_final,
            attraction_beta_table, box_size,
            center[0], center[1], center[2], 0.0,
            r_excl_table, balloon_stiffness, dummy_impulse
        )
        pos = wrap_positions(pos + disp, box_size)

        tree = cKDTree(pos, boxsize=box_size)
        near_pairs = tree.query_pairs(r=max_r_excl, output_type="ndarray")
        for _ in range(6):
            _resolve_particle_collisions_njit(
                pos, species, 1.0 / eff_m, near_pairs, r_excl_table, box_size
            )

    # --- 2. Determine central balloon placement and initial radius R0 ---
    # To prevent idle expansion if the box center happens to fall inside a large void,
    # start from the particle closest to the box center and push its surface at r0
    diff_c = pos - center
    diff_c -= box_size * np.round(diff_c / box_size)
    dists_raw = np.linalg.norm(diff_c, axis=1)
    anchor_idx = int(np.argmin(dists_raw))

    # Automatically place the balloon center slightly offset from the anchor particle (just before contact)
    r0 = 0.08
    offset_dir = diff_c[anchor_idx]
    norm_off = float(np.linalg.norm(offset_dir))
    if norm_off > 1e-8:
        raw_center = pos[anchor_idx] - (offset_dir / norm_off) * (r0 + radii_p[anchor_idx])
    else:
        raw_center = pos[anchor_idx] + np.array([r0 + radii_p[anchor_idx], 0.0, 0.0])

    center = np.array([
        wrap_1d(float(raw_center[0]), box_size),
        wrap_1d(float(raw_center[1]), box_size),
        wrap_1d(float(raw_center[2]), box_size),
    ], dtype=np.float64)

    max_r = min(r0 + max_strain * (0.5 * box_size), 0.46 * box_size)
    radii_seq = np.linspace(r0, max_r, n_strain_steps + 1)
    strains = (radii_seq - r0) / (0.5 * box_size)

    balloon_pressures = np.zeros_like(strains)
    network_tensions = np.zeros_like(strains)
    particle_impulse = np.zeros(n_particles, dtype=np.float64)
    initial_bonds = int(np.sum(deg)) // 2
    box_vol = box_size ** 3

    # Reference area for area normalization (uses geometric mean of r0 and current radius to prevent sharp decay by R0^2)
    ref_r_sq = max(r0 ** 2, 1e-4)

    for s_idx, r_balloon in enumerate(radii_seq):
        step_balloon_force_accum = 0.0
        step_excess_stretch_accum = 0.0
        particle_impulse.fill(0.0)

        for _ in range(relax_substeps):
            eff_m = 1.0 + mass_gain_table[species] * deg
            inv_m = 1.0 / eff_m

            disp, f_balloon_r, excess_stretch = _step_balloon_displacement_njit(
                pos, species, adj, deg, eff_m,
                noise_final, attraction_beta_table, box_size,
                center[0], center[1], center[2], float(r_balloon),
                r_excl_table, balloon_stiffness, particle_impulse
            )
            pos = wrap_positions(pos + disp, box_size)

            tree = cKDTree(pos, boxsize=box_size)
            near_pairs = tree.query_pairs(r=max_r_excl, output_type="ndarray")
            for _ in range(6):
                _resolve_particle_collisions_njit(
                    pos, species, inv_m, near_pairs, r_excl_table, box_size
                )

            step_balloon_force_accum += f_balloon_r
            step_excess_stretch_accum += excess_stretch

            if allow_bond_breaking and initial_bonds > 0:
                kernels.break_bonds_njit(
                    pos, species, adj, deg, r_break_table, p_break_table,
                    thermal_ratio=0.25, box_size=box_size
                )

        # 1) Radial contact stress of the balloon membrane (normalized by geometric mean area to mitigate excessive decay at large strains)
        eff_area = 4.0 * np.pi * np.sqrt(ref_r_sq * max(float(r_balloon) ** 2, 1e-6))
        balloon_pressures[s_idx] = (step_balloon_force_accum / relax_substeps) / eff_area
        # 2) Excess tensile energy density of the bond network (retains plastic flow and toughness at large strains)
        # Scale excess stretch energy per unit volume to match the order of magnitude of balloon stress
        network_tensions[s_idx] = 25.0 * (step_excess_stretch_accum / relax_substeps) / box_vol

    # Sum the net increments from the initial state (s_idx = 0)
    delta_balloon = np.maximum(balloon_pressures - balloon_pressures[0], 0.0)
    delta_network = np.maximum(network_tensions - network_tensions[0], 0.0)
    net_stress = delta_balloon + delta_network
    net_stress[0] = 0.0

    # --- 3. Calculate elastic modulus E via local linear regression (sliding window) ---
    peak_val = float(np.max(net_stress))
    peak_idx = int(np.argmax(net_stress))
    youngs_e = 0.0
    fit_strains = np.array([], dtype=np.float64)
    fit_stresses = np.array([], dtype=np.float64)

    if peak_val > 1e-9 and peak_idx >= 2:
        above_thresh = np.where(net_stress[: peak_idx + 1] >= 0.05 * peak_val)[0]
        start_idx = max(0, int(above_thresh[0]) - 1) if len(above_thresh) > 0 else 0
        end_limit_candidates = np.where(net_stress[start_idx : peak_idx + 1] >= 0.85 * peak_val)[0]
        end_idx = (
            start_idx + int(end_limit_candidates[0])
            if len(end_limit_candidates) > 0
            else peak_idx
        )
        end_idx = max(end_idx, min(start_idx + 3, peak_idx))

        avail_len = end_idx - start_idx + 1
        win_size = min(6, max(3, avail_len))

        best_score = -1.0
        best_slope = 0.0
        best_intercept = 0.0
        best_window = (start_idx, min(start_idx + win_size - 1, peak_idx))

        for w_start in range(start_idx, end_idx - win_size + 2):
            w_end = w_start + win_size
            s_win = strains[w_start:w_end]
            sig_win = net_stress[w_start:w_end]

            if np.std(s_win) < 1e-12:
                continue

            slope, intercept = np.polyfit(s_win, sig_win, 1)
            if slope <= 0.0:
                continue

            sig_pred = slope * s_win + intercept
            ss_res = float(np.sum((sig_win - sig_pred) ** 2))
            ss_tot = float(np.sum((sig_win - np.mean(sig_win)) ** 2))
            r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
            r2 = max(r2, 0.0)

            weight = r2 ** 2 if r2 >= 0.80 else r2 * 0.2
            score = slope * weight

            if score > best_score:
                best_score = score
                best_slope = float(slope)
                best_intercept = float(intercept)
                best_window = (w_start, w_end - 1)

        if best_score > 0.0:
            youngs_e = best_slope
            s_zero = max(0.0, -best_intercept / best_slope)
            s_right = min(float(strains[peak_idx]), float(strains[best_window[1]]) * 1.15)
            if s_right <= s_zero:
                s_right = float(strains[best_window[1]])
            fit_strains = np.linspace(s_zero, s_right, 20)
            fit_stresses = best_slope * fit_strains + best_intercept
        else:
            youngs_e = float(peak_val / strains[peak_idx])
            fit_strains = np.array([0.0, float(strains[peak_idx])])
            fit_stresses = youngs_e * fit_strains

    yield_stress = float(net_stress[peak_idx])
    yield_strain = float(strains[peak_idx])
    toughness = float(np.trapezoid(net_stress, strains))
    final_bonds = int(np.sum(deg)) // 2
    broken_frac = (
        float(initial_bonds - final_bonds) / float(initial_bonds)
        if initial_bonds > 0 else 0.0
    )

    return MechanicalProperties(
        youngs_modulus_e=youngs_e,
        yield_stress=yield_stress,
        yield_strain=yield_strain,
        toughness=toughness,
        broken_bond_fraction=broken_frac,
        strains=strains,
        stresses_zz=net_stress,
        particle_stress=particle_impulse,
        elastic_fit_strains=fit_strains,
        elastic_fit_stresses=fit_stresses,
    )


