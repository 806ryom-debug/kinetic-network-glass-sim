# kernels.py
import numpy as np
from numba import njit
from geometry import pbc_delta_1d, wrap_1d


@njit(cache=True)
def seed_numba(seed: int) -> None:
    """Set the internal random seed for Numba."""
    np.random.seed(seed)


@njit(cache=True)
def apply_collision_pairs_njit(
    positions: np.ndarray,
    unwrapped_pos: np.ndarray,
    species: np.ndarray,
    inv_mass: np.ndarray,
    pairs: np.ndarray,
    r_excl_table: np.ndarray,
    box_size: float,
) -> int:
    """Resolve overlaps for multi-component hard spheres over candidate pairs (@njit)."""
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

        if dist >= r_excl:
            continue

        resolved_count += 1
        if dist < 1e-8:
            ux = np.random.normal(0.0, 1.0)
            uy = np.random.normal(0.0, 1.0)
            uz = np.random.normal(0.0, 1.0)
            norm = np.sqrt(ux * ux + uy * uy + uz * uz)
            ux /= norm
            uy /= norm
            uz /= norm
        else:
            inv_d = 1.0 / dist
            ux = dx * inv_d
            uy = dy * inv_d
            uz = dz * inv_d

        overlap = r_excl - dist
        w_i = inv_mass[i]
        w_j = inv_mass[j]
        w_sum = w_i + w_j

        factor_i = overlap * (w_i / w_sum)
        factor_j = overlap * (w_j / w_sum)

        sx_i, sy_i, sz_i = ux * factor_i, uy * factor_i, uz * factor_i
        sx_j, sy_j, sz_j = -ux * factor_j, -uy * factor_j, -uz * factor_j

        positions[i, 0] = wrap_1d(positions[i, 0] + sx_i, box_size)
        positions[i, 1] = wrap_1d(positions[i, 1] + sy_i, box_size)
        positions[i, 2] = wrap_1d(positions[i, 2] + sz_i, box_size)

        positions[j, 0] = wrap_1d(positions[j, 0] + sx_j, box_size)
        positions[j, 1] = wrap_1d(positions[j, 1] + sy_j, box_size)
        positions[j, 2] = wrap_1d(positions[j, 2] + sz_j, box_size)

        unwrapped_pos[i, 0] += sx_i
        unwrapped_pos[i, 1] += sy_i
        unwrapped_pos[i, 2] += sz_i

        unwrapped_pos[j, 0] += sx_j
        unwrapped_pos[j, 1] += sy_j
        unwrapped_pos[j, 2] += sz_j

    return resolved_count


@njit(cache=True)
def _remove_directed_edge(
    adj_list: np.ndarray, degrees: np.ndarray, src: int, dst: int
) -> None:
    """Remove a directed adjacency entry (src -> dst) and fill the gap with the last element."""
    deg = degrees[src]
    for idx in range(deg):
        if adj_list[src, idx] == dst:
            last_idx = deg - 1
            adj_list[src, idx] = adj_list[src, last_idx]
            adj_list[src, last_idx] = -1
            degrees[src] = last_idx
            break


@njit(cache=True)
def remove_bond(
    adj_list: np.ndarray, degrees: np.ndarray, i: int, j: int
) -> None:
    """Remove an undirected bond (i, j) from both adjacency lists."""
    _remove_directed_edge(adj_list, degrees, i, j)
    _remove_directed_edge(adj_list, degrees, j, i)


@njit(cache=True)
def add_bond(
    adj_list: np.ndarray, degrees: np.ndarray, i: int, j: int
) -> None:
    """Append an undirected bond (i, j) to both adjacency lists."""
    adj_list[i, degrees[i]] = j
    degrees[i] += 1
    adj_list[j, degrees[j]] = i
    degrees[j] += 1


@njit(cache=True)
def is_bonded(
    adj_list: np.ndarray, degrees: np.ndarray, i: int, j: int
) -> bool:
    """Check whether particles i and j are already bonded."""
    for idx in range(degrees[i]):
        if adj_list[i, idx] == j:
            return True
    return False


@njit(cache=True)
def compute_step_displacement_njit(
    positions: np.ndarray,
    species: np.ndarray,
    adj_list: np.ndarray,
    degrees: np.ndarray,
    effective_mass: np.ndarray,
    current_noise: float,
    attraction_beta_table: np.ndarray,
    box_size: float,
) -> np.ndarray:
    """Compute per-step displacement (species-dependent short-range bond attraction + thermal fluctuations) using @njit."""
    n_particles = len(degrees)
    displacement = np.zeros((n_particles, 3), dtype=np.float64)

    for i in range(n_particles):
        deg = degrees[i]
        inv_m = 1.0 / effective_mass[i]
        inv_sqrt_m = np.sqrt(inv_m)

        fx, fy, fz = 0.0, 0.0, 0.0
        if deg > 0:
            sp_i = species[i]
            px, py, pz = positions[i, 0], positions[i, 1], positions[i, 2]
            sum_x, sum_y, sum_z = 0.0, 0.0, 0.0
            for idx in range(deg):
                j = adj_list[i, idx]
                beta = attraction_beta_table[sp_i, species[j]]
                sum_x += beta * pbc_delta_1d(positions[j, 0] - px, box_size)
                sum_y += beta * pbc_delta_1d(positions[j, 1] - py, box_size)
                sum_z += beta * pbc_delta_1d(positions[j, 2] - pz, box_size)

            scale = inv_m / deg
            fx = sum_x * scale
            fy = sum_y * scale
            fz = sum_z * scale

        noise_scale = current_noise * inv_sqrt_m
        displacement[i, 0] = fx + np.random.normal(0.0, noise_scale)
        displacement[i, 1] = fy + np.random.normal(0.0, noise_scale)
        displacement[i, 2] = fz + np.random.normal(0.0, noise_scale)

    return displacement


@njit(cache=True)
def break_bonds_njit(
    positions: np.ndarray,
    species: np.ndarray,
    adj_list: np.ndarray,
    degrees: np.ndarray,
    r_break_table: np.ndarray,
    p_break_table: np.ndarray,
    thermal_ratio: float,
    box_size: float,
) -> None:
    """Perform species-dependent reversible bond breaking (@njit)."""
    n_particles = len(degrees)
    for i in range(n_particles):
        sp_i = species[i]
        idx = 0
        while idx < degrees[i]:
            j = adj_list[i, idx]
            if i < j:
                sp_j = species[j]
                r_break = r_break_table[sp_i, sp_j]
                p_break = p_break_table[sp_i, sp_j] * thermal_ratio

                dx = pbc_delta_1d(positions[i, 0] - positions[j, 0], box_size)
                dy = pbc_delta_1d(positions[i, 1] - positions[j, 1], box_size)
                dz = pbc_delta_1d(positions[i, 2] - positions[j, 2], box_size)
                dist_sq = dx * dx + dy * dy + dz * dz

                if dist_sq > r_break * r_break and np.random.random() < p_break:
                    remove_bond(adj_list, degrees, i, j)
                    continue
            idx += 1


@njit(cache=True)
def form_bonds_njit(
    positions: np.ndarray,
    species: np.ndarray,
    adj_list: np.ndarray,
    degrees: np.ndarray,
    candidates: np.ndarray,
    max_bonds_table: np.ndarray,
    r_bind_table: np.ndarray,
    p_bind_table: np.ndarray,
    box_size: float,
) -> None:
    """Form bonds for candidate pairs considering species pair types, distance, and valence limits (@njit)."""
    num_candidates = candidates.shape[0]
    if num_candidates == 0:
        return

    order = np.random.permutation(num_candidates)
    for k in range(num_candidates):
        row = order[k]
        i = candidates[row, 0]
        j = candidates[row, 1]

        sp_i = species[i]
        sp_j = species[j]

        if degrees[i] < max_bonds_table[sp_i] and degrees[j] < max_bonds_table[sp_j]:
            p_bind = p_bind_table[sp_i, sp_j]
            r_bind = r_bind_table[sp_i, sp_j]
            if p_bind <= 0.0 or r_bind <= 0.0:
                continue

            dx = pbc_delta_1d(positions[i, 0] - positions[j, 0], box_size)
            dy = pbc_delta_1d(positions[i, 1] - positions[j, 1], box_size)
            dz = pbc_delta_1d(positions[i, 2] - positions[j, 2], box_size)
            dist_sq = dx * dx + dy * dy + dz * dz

            if dist_sq <= r_bind * r_bind:
                if not is_bonded(adj_list, degrees, i, j):
                    if np.random.random() < p_bind:
                        add_bond(adj_list, degrees, i, j)
