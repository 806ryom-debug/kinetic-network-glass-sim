# analysis/metrics.py
from collections import deque
from dataclasses import dataclass
from itertools import combinations_with_replacement
import numpy as np
from scipy.spatial import cKDTree
from geometry import pbc_diff, wrap_positions


@dataclass
class AnalysisResult:
    """Data container holding post-analysis calculation results."""
    species_names: list[str]
    mean_degrees: dict[str, float]
    r_vals: np.ndarray
    rdfs: dict[tuple[int, int], np.ndarray]
    angles: dict[tuple[int, int, int], np.ndarray]
    qn_distributions: dict[str, np.ndarray]   
    ring_sizes: np.ndarray
    ring_counts: np.ndarray
    porosity: float
    largest_cluster_fraction: float


def calculate_mean_degrees(
    species: np.ndarray, degrees: np.ndarray, species_names: list[str]
) -> dict[str, float]:
    """Calculate the mean coordination number for each species."""
    result = {}
    for sp_id, name in enumerate(species_names):
        mask = species == sp_id
        result[name] = float(np.mean(degrees[mask])) if np.any(mask) else 0.0
    return result


def calculate_porosity(
    positions: np.ndarray,
    species: np.ndarray,
    r_excl_table: np.ndarray,
    box_size: float = 1.0,
    n_samples: int = 50000,
    seed: int = 42,
) -> float:
    """
    Calculate porosity using Monte Carlo sampling and cKDTree.
    The effective radius of each species i is set to half the like-pair exclusion distance (r_excl_table[i, i] / 2.0).
    """
    if len(positions) == 0:
        return 1.0

    # Particle radius for each species (half of the diagonal elements)
    radii_per_species = 0.5 * np.diag(r_excl_table)
    particle_radii = radii_per_species[species]
    max_radius = float(np.max(particle_radii))

    if max_radius <= 0.0:
        return 1.0

    rng = np.random.default_rng(seed)
    test_points = rng.random((n_samples, 3)) * box_size

    wrapped_pos = wrap_positions(positions, box_size)
    tree = cKDTree(wrapped_pos, boxsize=box_size)

    # Query only the nearest neighbor within the maximum particle radius
    dists, nearest_idx = tree.query(test_points, k=1, distance_upper_bound=max_radius)

    is_occupied = np.zeros(n_samples, dtype=bool)
    valid_mask = np.isfinite(dists)
    is_occupied[valid_mask] = dists[valid_mask] < particle_radii[nearest_idx[valid_mask]]

    porosity = 1.0 - (float(np.sum(is_occupied)) / float(n_samples))
    return porosity


def calculate_largest_cluster_fraction(
    adj_list: np.ndarray,
    degrees: np.ndarray,
) -> float:
    """
    Calculate the fraction of particles belonging to the largest connected component of the network (0.0 to 1.0).
    """
    n_nodes = len(degrees)
    if n_nodes == 0:
        return 0.0

    deg_int = degrees.astype(np.int32)
    visited = np.zeros(n_nodes, dtype=bool)
    max_cluster_size = 0

    for start_node in range(n_nodes):
        if visited[start_node]:
            continue

        if deg_int[start_node] == 0:
            visited[start_node] = True
            if max_cluster_size < 1:
                max_cluster_size = 1
            continue

        visited[start_node] = True
        queue = deque([start_node])
        cluster_size = 0

        while queue:
            curr = queue.popleft()
            cluster_size += 1
            for idx in range(deg_int[curr]):
                nxt = adj_list[curr, idx]
                if not visited[nxt]:
                    visited[nxt] = True
                    queue.append(nxt)

        if cluster_size > max_cluster_size:
            max_cluster_size = cluster_size

    return float(max_cluster_size) / float(n_nodes)


def calculate_partial_rdfs(
    positions: np.ndarray,
    species: np.ndarray,
    num_species: int,
    num_bins: int = 55,
    r_max: float = 0.5,
    box_size: float = 1.0,
) -> tuple[np.ndarray, dict[tuple[int, int], np.ndarray]]:
    """Calculate partial radial distribution functions g_ab(r) for all species pair combinations using cKDTree."""
    wrapped_pos = wrap_positions(positions, box_size)
    tree = cKDTree(wrapped_pos, boxsize=box_size)
    pairs = tree.query_pairs(r=r_max, output_type="ndarray")

    bin_edges = np.linspace(1e-5, r_max, num_bins + 1)
    dr = bin_edges[1:] - bin_edges[:-1]
    radii = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    shell_volumes = 4.0 * np.pi * (radii ** 2) * dr

    pair_types = list(combinations_with_replacement(range(num_species), 2))
    counts_map = {pair: np.zeros(num_bins, dtype=np.float64) for pair in pair_types}

    if len(pairs) > 0:
        sp_i = species[pairs[:, 0]]
        sp_j = species[pairs[:, 1]]
        diff = pbc_diff(wrapped_pos[pairs[:, 0]], wrapped_pos[pairs[:, 1]], box_size)
        dists = np.linalg.norm(diff, axis=1)

        for a, b in pair_types:
            if a == b:
                mask = (sp_i == a) & (sp_j == b)
            else:
                mask = ((sp_i == a) & (sp_j == b)) | ((sp_i == b) & (sp_j == a))
            hist, _ = np.histogram(dists[mask], bins=bin_edges)
            counts_map[(a, b)] = hist.astype(np.float64)

    volume = box_size ** 3
    counts_by_type = {sp_id: int(np.sum(species == sp_id)) for sp_id in range(num_species)}

    rdfs: dict[tuple[int, int], np.ndarray] = {}
    for (a, b), counts in counts_map.items():
        n_a = counts_by_type[a]
        n_b = counts_by_type[b]
        if n_a == 0 or n_b == 0:
            rdfs[(a, b)] = np.zeros_like(radii)
            continue

        if a == b:
            norm_factor = (n_a * (n_a - 1) / 2.0) * (shell_volumes / volume)
        else:
            norm_factor = (n_a * n_b) * (shell_volumes / volume)

        rdfs[(a, b)] = np.divide(
            counts, norm_factor, out=np.zeros_like(radii), where=norm_factor > 0
        )

    return radii, rdfs


def calculate_bond_angles(
    positions: np.ndarray,
    species: np.ndarray,
    adj_list: np.ndarray,
    degrees: np.ndarray,
    box_size: float = 1.0,
) -> dict[tuple[int, int, int], np.ndarray]:
    """Dynamically calculate bond angles (in degrees) for all triplets (sp_a, sp_center, sp_b)."""
    deg_int = degrees.astype(np.int32)
    angles_dict: dict[tuple[int, int, int], list[float]] = {}

    for i in range(len(positions)):
        deg = deg_int[i]
        if deg < 2:
            continue

        nbrs = adj_list[i, :deg]
        vecs = pbc_diff(positions[nbrs], positions[i], box_size)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        valid = norms[:, 0] > 1e-12
        if np.sum(valid) < 2:
            continue

        unit_vecs = vecs[valid] / norms[valid]
        valid_nbrs = nbrs[valid]
        sp_center = int(species[i])

        for a in range(len(valid_nbrs)):
            for b in range(a + 1, len(valid_nbrs)):
                sp_a = int(species[valid_nbrs[a]])
                sp_b = int(species[valid_nbrs[b]])
                end1, end2 = (sp_a, sp_b) if sp_a <= sp_b else (sp_b, sp_a)
                triplet = (end1, sp_center, end2)

                cos_theta = np.clip(np.dot(unit_vecs[a], unit_vecs[b]), -1.0, 1.0)
                deg_angle = float(np.degrees(np.arccos(cos_theta)))
                angles_dict.setdefault(triplet, []).append(deg_angle)

    return {k: np.array(v, dtype=np.float64) for k, v in angles_dict.items()}


def calculate_qn_distributions(
    species: np.ndarray,
    adj_list: np.ndarray,
    degrees: np.ndarray,
    species_names: list[str],
    max_q: int = 4,
) -> dict[str, np.ndarray]:
    """
    Calculate Q^n distributions (Q^0 .. Q^max_q) based on the number of bridging atoms n (neighbor nodes with degree >= 2)
    for network-forming species (species with mean coordination number > 2.2).
    """
    deg_int = degrees.astype(np.int32)
    qn_results: dict[str, np.ndarray] = {}

    for sp_id, name in enumerate(species_names):
        sp_indices = np.where(species == sp_id)[0]
        if len(sp_indices) == 0:
            continue

        if np.mean(deg_int[sp_indices]) <= 2.2:
            continue

        counts = np.zeros(max_q + 1, dtype=np.float64)
        for i in sp_indices:
            nbrs = adj_list[i, : deg_int[i]]
            bridging_count = int(np.sum(deg_int[nbrs] >= 2))
            q_idx = min(bridging_count, max_q)
            counts[q_idx] += 1.0

        qn_results[name] = counts / len(sp_indices)

    return qn_results


def calculate_ring_statistics(
    adj_list: np.ndarray,
    degrees: np.ndarray,
    max_ring_size: int = 12,
    sample_edges: int | None = 3000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate the size distribution of shortest cycles (primitive rings: 3-membered to max_ring_size-membered rings)
    via breadth-first search (BFS) after temporarily removing each bond (u, v).
    """
    deg_int = degrees.astype(np.int32)
    n_nodes = len(deg_int)

    neighbors = [adj_list[i, : deg_int[i]].tolist() for i in range(n_nodes)]

    edges = []
    for u in range(n_nodes):
        for v in neighbors[u]:
            if u < v:
                edges.append((u, v))

    if len(edges) == 0:
        sizes = np.arange(3, max_ring_size + 1)
        return sizes, np.zeros_like(sizes, dtype=np.float64)

    scale_factor = 1.0
    if sample_edges is not None and len(edges) > sample_edges:
        rng = np.random.default_rng(seed)
        sampled_idx = rng.choice(len(edges), size=sample_edges, replace=False)
        target_edges = [edges[idx] for idx in sampled_idx]
        scale_factor = len(edges) / float(sample_edges)
    else:
        target_edges = edges

    ring_hist = np.zeros(max_ring_size + 1, dtype=np.float64)
    max_depth = max_ring_size - 1

    for u, v in target_edges:
        visited = {u: 0}
        queue = deque([(u, 0)])
        found_dist = -1

        while queue:
            curr, dist = queue.popleft()
            if dist >= max_depth:
                continue

            next_dist = dist + 1
            for nxt in neighbors[curr]:
                if curr == u and nxt == v:
                    continue
                if nxt == v:
                    found_dist = next_dist
                    break
                if nxt not in visited:
                    visited[nxt] = next_dist
                    queue.append((nxt, next_dist))

            if found_dist != -1:
                break

        if found_dist != -1:
            ring_len = found_dist + 1
            if 3 <= ring_len <= max_ring_size:
                ring_hist[ring_len] += scale_factor / float(ring_len)

    sizes = np.arange(3, max_ring_size + 1)
    return sizes, ring_hist[3:]


def run_all_metrics(
    positions: np.ndarray,
    species: np.ndarray,
    species_names: list[str],
    adj_list: np.ndarray,
    degrees: np.ndarray,
    r_excl_table: np.ndarray,
    box_size: float,
    rdf_bins: int = 55,
    rdf_r_max: float = 0.5,
    max_ring_size: int = 12,
) -> AnalysisResult:
    num_species = len(species_names)
    mean_degrees = calculate_mean_degrees(species, degrees, species_names)
    r_vals, rdfs = calculate_partial_rdfs(
        positions, species, num_species, rdf_bins, rdf_r_max, box_size
    )
    angles = calculate_bond_angles(positions, species, adj_list, degrees, box_size)
    qn_dists = calculate_qn_distributions(species, adj_list, degrees, species_names)
    ring_sizes, ring_counts = calculate_ring_statistics(
        adj_list, degrees, max_ring_size=max_ring_size
    )
    porosity = calculate_porosity(positions, species, r_excl_table, box_size)
    largest_cluster_frac = calculate_largest_cluster_fraction(adj_list, degrees)
    return AnalysisResult(
        species_names=species_names,
        mean_degrees=mean_degrees,
        r_vals=r_vals,
        rdfs=rdfs,
        angles=angles,
        qn_distributions=qn_dists,
        ring_sizes=ring_sizes,
        ring_counts=ring_counts,
        porosity=porosity,
        largest_cluster_fraction=largest_cluster_frac,
    )
