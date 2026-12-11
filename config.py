# config.py
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
import numpy as np



@dataclass(frozen=True)
class SimulationConfig:
    # Output & experiment identification settings
    output_dir: str = "results"
    run_name: str = "quenched_SiO2glass"
    # Basic settings
    n_particles: int = 10000
    box_size: float = 3.2
    seed: int = 42
    steps: int = 800
    log_interval: int = 100          # Step interval for printing progress logs

    # Cooling schedule (quench)
    quench_steps: int = 100          # Number of steps to cool down to cryogenic temperature
    noise_init: float = 0.025        # Initial high-temperature noise
    noise_final: float = 0.0001      # Final low-temperature noise (solidification)

    # ---------------------------------------------------------
    # N-component settings (number of elements equals number of species N)
    # Example: For 3 components, provide 3 elements and expand the matrices below to 3x3
    # ---------------------------------------------------------
    species_names: tuple[str, ...] = ("Si", "O")
    species_fractions: tuple[float, ...] = (1.0 / 3.0, 2.0 / 3.0)
    max_bonds_per_species: tuple[int, ...] = (4, 2)
    core_min_degree: int | None = None
    mass_gain_per_species: tuple[float, ...] = (0.15, 0.05)

    # ---------------------------------------------------------
    # N x N tables (per pair: [species_i, species_j])
    # ---------------------------------------------------------
    r_excl_matrix: tuple[tuple[float, ...], ...] = (
        (0.180, 0.095),
        (0.095, 0.155),
    )
    r_bind_matrix: tuple[tuple[float, ...], ...] = (
        (0.000, 0.145),
        (0.145, 0.000),
    )
    r_break_matrix: tuple[tuple[float, ...], ...] = (
        (0.000, 0.165),
        (0.165, 0.000),
    )
    p_bind_matrix: tuple[tuple[float, ...], ...] = (
        (0.00, 0.80),
        (0.80, 0.00),
    )
    p_break_matrix: tuple[tuple[float, ...], ...] = (
        (0.00, 0.35),
        (0.35, 0.00),
    )
    attraction_beta_matrix: tuple[tuple[float, ...], ...] = (
        (0.00, 0.28),
        (0.28, 0.00),
    )

# Neighbor list & spatial partitioning settings
    skin_mult: float = 1.15          # Skin multiplier to pad the neighbor search radius

    # Save path
    @property
    def data_path(self) -> Path:
        """Auto-generate the destination .npz file path (e.g., results/quenched_SiO2glass.npz)."""
        return Path(self.output_dir) / f"{self.run_name}.npz"

    def with_run_name(self, run_name: str) -> "SimulationConfig":
        """Return a new config instance with only the run_name overridden."""
        return replace(self, run_name=run_name)

    @classmethod
    def from_npz(cls, data_path: str | Path) -> "SimulationConfig":
        """Restore SimulationConfig from a saved .npz file."""
        path = Path(data_path)
        default = cls()

        def to_matrix(arr: np.ndarray) -> tuple[tuple[float, ...], ...]:
            return tuple(tuple(float(x) for x in row) for row in arr)

        with np.load(path) as data:
            species_names = tuple(str(s) for s in data["species_names"])
            n_sp = len(species_names)

            # Composition fractions
            if "species_fractions" in data:
                species_fractions = tuple(float(x) for x in data["species_fractions"])
            else:
                sp_arr = data["species"]
                total = max(len(sp_arr), 1)
                species_fractions = tuple(
                    float(np.sum(sp_arr == i)) / total for i in range(n_sp)
                )

            # Maximum bond counts
            if "max_bonds_table" in data:
                max_bonds = tuple(int(x) for x in data["max_bonds_table"])
            else:
                max_bonds = tuple(int(data["adj_list"].shape[1]) for _ in range(n_sp))

            # Restore core_min_degree (None if -1 or not saved)
            core_min: int | None = None
            if "core_min_degree" in data:
                val = int(data["core_min_degree"])
                core_min = None if val < 0 else val

            # Bond distances & probabilities
            r_excl_mat = to_matrix(data["r_excl_table"])
            r_break_mat = to_matrix(data["r_break_table"])
            p_break_mat = to_matrix(data["p_break_table"])
            r_bind_mat = (
                to_matrix(data["r_bind_table"])
                if "r_bind_table" in data
                else tuple(
                    tuple(round(max(0.0, x - 0.02), 4) for x in row)
                    for row in r_break_mat
                )
            )
            p_bind_mat = (
                to_matrix(data["p_bind_table"])
                if "p_bind_table" in data
                else tuple(
                    tuple(0.80 if x > 0 else 0.0 for x in row)
                    for row in r_break_mat
                )
            )

            return cls(
                output_dir=str(path.parent),
                run_name=str(data["run_name"]) if "run_name" in data else path.stem,
                n_particles=int(data["n_particles"]) if "n_particles" in data else len(data["final_positions"]),
                box_size=float(data["box_size"]),
                seed=int(data["seed"]),
                steps=int(data["steps"]),
                quench_steps=int(data["quench_steps"]) if "quench_steps" in data else default.quench_steps,
                noise_init=float(data["noise_init"]) if "noise_init" in data else default.noise_init,
                noise_final=float(data["noise_final"]),
                species_names=species_names,
                species_fractions=species_fractions,
                max_bonds_per_species=max_bonds,
                core_min_degree=core_min,
                mass_gain_per_species=tuple(float(x) for x in data["mass_gain_table"]),
                r_excl_matrix=r_excl_mat,
                r_bind_matrix=r_bind_mat,
                r_break_matrix=r_break_mat,
                p_bind_matrix=p_bind_mat,
                p_break_matrix=p_break_mat,
                attraction_beta_matrix=to_matrix(data["attraction_beta_table"]),
                skin_mult=float(data["skin_mult"]),
            )

    def __post_init__(self) -> None:

        n = len(self.species_names)
        if n == 0:
            raise ValueError("species_names must contain at least one species.")

        if self.core_min_degree is not None:
            if self.core_min_degree < 1:
                raise ValueError(
                    f"core_min_degree must be >= 1, got {self.core_min_degree}"
                )
            if self.core_min_degree > self.max_bonds_global:
                raise ValueError(
                    f"core_min_degree ({self.core_min_degree}) cannot exceed "
                    f"max_bonds_global ({self.max_bonds_global})"
                )

        # Validate lengths of 1D parameters
        params_1d = {
            "species_fractions": self.species_fractions,
            "max_bonds_per_species": self.max_bonds_per_species,
            "mass_gain_per_species": self.mass_gain_per_species,
        }
        for name, param in params_1d.items():
            if len(param) != n:
                raise ValueError(f"{name} length ({len(param)}) must match species_names ({n}).")

        if not np.isclose(sum(self.species_fractions), 1.0):
            raise ValueError(f"species_fractions must sum to 1.0, got {sum(self.species_fractions)}")

        # Validate shape (N, N) of 2D matrices
        matrices = {
            "r_excl_matrix": self.r_excl_matrix,
            "r_bind_matrix": self.r_bind_matrix,
            "r_break_matrix": self.r_break_matrix,
            "p_bind_matrix": self.p_bind_matrix,
            "p_break_matrix": self.p_break_matrix,
            "attraction_beta_matrix": self.attraction_beta_matrix,
        }
        for name, mat in matrices.items():
            if len(mat) != n or any(len(row) != n for row in mat):
                raise ValueError(f"{name} must be an {n}x{n} matrix.")

    @property
    def num_species(self) -> int:
        return len(self.species_names)

    # --- Array conversion properties for Numba / NumPy operations ---
    @property
    def max_bonds_table(self) -> np.ndarray:
        return np.array(self.max_bonds_per_species, dtype=np.int32)

    @property
    def max_bonds_global(self) -> int:
        """Maximum bond count for allocating the adjacency list."""
        return int(np.max(self.max_bonds_table))

    @property
    def mass_gain_table(self) -> np.ndarray:
        return np.array(self.mass_gain_per_species, dtype=np.float64)

    @property
    def r_excl_table(self) -> np.ndarray:
        return np.array(self.r_excl_matrix, dtype=np.float64)

    @property
    def r_bind_table(self) -> np.ndarray:
        return np.array(self.r_bind_matrix, dtype=np.float64)

    @property
    def r_break_table(self) -> np.ndarray:
        return np.array(self.r_break_matrix, dtype=np.float64)

    @property
    def p_bind_table(self) -> np.ndarray:
        return np.array(self.p_bind_matrix, dtype=np.float64)

    @property
    def p_break_table(self) -> np.ndarray:
        return np.array(self.p_break_matrix, dtype=np.float64)

    @property
    def attraction_beta_table(self) -> np.ndarray:
        return np.array(self.attraction_beta_matrix, dtype=np.float64)


@dataclass(frozen=True)
class AnalysisConfig:
    # Output & run ID settings
    output_dir: str = "results"
    run_name: str = "quenched_SiO2glass"
    # Post-analysis settings
    rdf_bins: int = 55
    rdf_r_max: float = 0.5

    # Plot settings (auto-generated from .npz data if None)
    title: str | None = None
    suptitle: str | None = None
    color: str = "crimson"
    cmap: str = "plasma"
    dpi: int = 300

    # Color palette and marker sizes for N-component plotting
    species_colors: tuple[str, ...] = (
        "royalblue", "crimson", "seagreen", "darkorange", "mediumpurple", "gold", "teal"
    )
    species_sizes: tuple[float, ...] = (110.0, 45.0, 75.0, 65.0, 85.0)
    pair_colors: tuple[str, ...] = (
        "purple", "royalblue", "crimson", "seagreen", "darkorange", "teal", "brown"
    )
    run_mechanics: bool = False  # Off by default

    @property
    def image_path(self) -> Path:
        """Auto-generate the destination .png image path (e.g., results/quenched_SiO2glass.png)."""
        return Path(self.output_dir) / f"{self.run_name}.png"

    @property
    def mechanics_image_path(self) -> Path:
        """Destination path for the mechanical test sheet (e.g., results/quenched_SiO2glass_mechanics.png)."""
        return Path(self.output_dir) / f"{self.run_name}_mechanics.png"

    def with_run_name(self, run_name: str, run_mechanics: bool | None = None) -> "AnalysisConfig":
        """Return a new config with run_name (and optionally the mechanical test flag) overridden."""
        mech = self.run_mechanics if run_mechanics is None else run_mechanics
        return replace(self, run_name=run_name, run_mechanics=mech)
DEFAULT_SIM_CONFIG = SimulationConfig()
DEFAULT_ANALYSIS_CONFIG = AnalysisConfig()
