# presets.py
from dataclasses import replace
from typing import Any
from config import DEFAULT_SIM_CONFIG, SimulationConfig

# =========================================================
# 1. Material & Composition Presets (Coordination Geometry & Interaction Matrices)
# =========================================================
MATERIAL_PRESETS: dict[str, SimulationConfig] = {
        # ⓪ Cloud Web Demo (Fast execution on Streamlit Community Cloud with constant density)
    "Quick Web Demo: SiO2 Glass (N=3,000 / Fast Cloud Run)": replace(
        DEFAULT_SIM_CONFIG,
        run_name="web_demo_sio2",
        n_particles=3000,
        box_size=2.142,
        steps=500,
        quench_steps=80,
    ),
# ① Basic 4-coordinated network (tetrahedral SiO4)
    "SiO2 (Silica Glass / 4-Coordinated Tetrahedral)": DEFAULT_SIM_CONFIG,
   # ② Ternary modified glass
    "SiO2-Na2O (Soda-Silicate Glass)": replace(
        DEFAULT_SIM_CONFIG,
        run_name="soda_silicate_glass",
        box_size=3.2,
        species_names=("Si", "O", "Na"),
        species_fractions=(0.25, 0.60, 0.15),
        max_bonds_per_species=(4, 2, 1),
        core_min_degree=None,
        mass_gain_per_species=(0.15, 0.05, 0.01),
        r_excl_matrix=(
            (0.180, 0.095, 0.160),
            (0.095, 0.155, 0.115),
            (0.160, 0.115, 0.150),
        ),
        r_bind_matrix=(
            (0.000, 0.145, 0.000),
            (0.145, 0.000, 0.165),
            (0.000, 0.165, 0.000),
        ),
        r_break_matrix=(
            (0.000, 0.165, 0.000),
            (0.165, 0.000, 0.185),
            (0.000, 0.185, 0.000),
        ),
        p_bind_matrix=(
            (0.00, 0.80, 0.00),
            (0.80, 0.00, 0.60),
            (0.00, 0.60, 0.00),
        ),
        p_break_matrix=(
            (0.00, 0.35, 0.00),
            (0.35, 0.00, 0.65),
            (0.00, 0.65, 0.00),
        ),
        attraction_beta_matrix=(
            (0.00, 0.28, 0.00),
            (0.28, 0.00, 0.15),
            (0.00, 0.15, 0.00),
        ),
    ),

    # ③ Basic 3-coordinated network (trigonal planar BO3 / boroxol rings)
    "B2O3 (Diboron Trioxide / 3-Coordinated Trigonal Planar)": replace(
        DEFAULT_SIM_CONFIG,
        run_name="b2o3_glass",
        box_size=3.08,
        core_min_degree=3,
        species_names=("B", "O"),
        species_fractions=(0.40, 0.60),
        max_bonds_per_species=(3, 2),
        mass_gain_per_species=(0.18, 0.06),
        r_excl_matrix=(
            (0.160, 0.085),
            (0.085, 0.150),
        ),
        r_bind_matrix=(
            (0.000, 0.130),
            (0.130, 0.000),
        ),
        r_break_matrix=(
            (0.000, 0.150),
            (0.150, 0.000),
        ),
        p_bind_matrix=(
            (0.00, 0.85),
            (0.85, 0.00),
        ),
        p_break_matrix=(
            (0.00, 0.35),
            (0.35, 0.00),
        ),
        attraction_beta_matrix=(
            (0.00, 0.30),
            (0.30, 0.00),
        ),
    ),

    # ④ Ternary mixed-network glass (borosilicate glass: SiO2 : B2O3 = 2 : 1)
    # Strict stoichiometric atomic ratio Si : B : O = 2 : 2 : 7
    "SiO2-B2O3 (Borosilicate Glass / Mixed 4- & 3-Coordinated)": replace(
        DEFAULT_SIM_CONFIG,
        run_name="borosilicate_glass",
        box_size=3.14,
        core_min_degree=3,  # Measure both Si(4) and B(3) as network backbone cores
        species_names=("Si", "B", "O"),
        species_fractions=(2.0 / 11.0, 2.0 / 11.0, 7.0 / 11.0),
        max_bonds_per_species=(4, 3, 2),
        mass_gain_per_species=(0.15, 0.18, 0.05),
        r_excl_matrix=(
            (0.180, 0.170, 0.095),  # Si - [Si, B, O]
            (0.170, 0.155, 0.085),  # B  - [Si, B, O]
            (0.095, 0.085, 0.152),  # O  - [Si, B, O]
        ),
        r_bind_matrix=(
            (0.000, 0.000, 0.145),
            (0.000, 0.000, 0.130),
            (0.145, 0.130, 0.000),
        ),
        r_break_matrix=(
            (0.000, 0.000, 0.165),
            (0.000, 0.000, 0.150),
            (0.165, 0.150, 0.000),
        ),
        p_bind_matrix=(
            (0.00, 0.00, 0.80),
            (0.00, 0.00, 0.85),
            (0.80, 0.85, 0.00),
        ),
        p_break_matrix=(
            (0.00, 0.00, 0.35),
            (0.00, 0.00, 0.35),
            (0.35, 0.35, 0.00),
        ),
        attraction_beta_matrix=(
            (0.00, 0.00, 0.28),
            (0.00, 0.00, 0.30),
            (0.28, 0.30, 0.00),
        ),
    ),

   
    # ⑤ Chalcogenide glass (GeSe2 / 4-2 coordinated covalent network)
    # Assuming Se has a larger atomic radius than O, scale up box_size and distance thresholds
    "GeSe2 (Chalcogenide Glass / Mixed Chain & Tetrahedral)": replace(
        DEFAULT_SIM_CONFIG,
        run_name="gese2_glass",
        box_size=3.45,
        core_min_degree=4,
        species_names=("Ge", "Se"),
        species_fractions=(1.0 / 3.0, 2.0 / 3.0),
        max_bonds_per_species=(4, 2),
        mass_gain_per_species=(0.20, 0.12),
        r_excl_matrix=(
            (0.200, 0.115),
            (0.115, 0.180),
        ),
        r_bind_matrix=(
            (0.000, 0.165),
            (0.165, 0.000),
        ),
        r_break_matrix=(
            (0.000, 0.190),
            (0.190, 0.000),
        ),
        p_bind_matrix=(
            (0.00, 0.78),
            (0.78, 0.00),
        ),
        p_break_matrix=(
            (0.00, 0.40),
            (0.40, 0.00),
        ),
        attraction_beta_matrix=(
            (0.00, 0.25),
            (0.25, 0.00),
        ),
    ),
 # ⑥ Soft matter (DNA nanostar / patchy particle gel)
    # Linker (valence 2) and Capper (valence 1) compete to bind Tetramer (valence 4), controlling gelation
    "DNA Nanostar (Soft Matter / Patchy Particle Gel)": replace(
        DEFAULT_SIM_CONFIG,
        run_name="dna_nanostar_gel",
        species_names=("Tetramer", "Linker", "Capper"),
        species_fractions=(0.30, 0.60, 0.10),
        max_bonds_per_species=(4, 2, 1),
        core_min_degree=3,
        mass_gain_per_species=(0.15, 0.05, 0.05),
        r_excl_matrix=(
            (0.180, 0.100, 0.110),
            (0.100, 0.150, 0.140),
            (0.110, 0.140, 0.150),
        ),
        r_bind_matrix=(
            (0.000, 0.150, 0.155),
            (0.150, 0.000, 0.000),
            (0.155, 0.000, 0.000),
        ),
        r_break_matrix=(
            (0.000, 0.175, 0.180),
            (0.175, 0.000, 0.000),
            (0.180, 0.000, 0.000),
        ),
        p_bind_matrix=(
            (0.00, 0.85, 0.85),
            (0.85, 0.00, 0.00),
            (0.85, 0.00, 0.00),
        ),
        p_break_matrix=(
            (0.00, 0.30, 0.35),
            (0.30, 0.00, 0.00),
            (0.35, 0.00, 0.00),
        ),
        attraction_beta_matrix=(
            (0.00, 0.26, 0.24),
            (0.26, 0.00, 0.00),
            (0.24, 0.00, 0.00),
        ),
    ),
    # ⑦ Porous aerogel design (Target: porosity 65–70%, largest cluster >99%, high compressive strength)
    "SiO2 Aerogel (High-Porosity & High-Stiffness Truss Backbone)": replace(
        DEFAULT_SIM_CONFIG,
        run_name="silica_aerogel_high_strength",
        n_particles=10000,
        box_size=3.70,
        steps=2000,
        quench_steps=1200,
        noise_init=0.032,
        noise_final=0.00005,
        core_min_degree=4,
        species_names=("Si", "O"),
        species_fractions=(1.0 / 3.0, 2.0 / 3.0),
        max_bonds_per_species=(4, 2),
        mass_gain_per_species=(0.20, 0.06),
        r_excl_matrix=(
            (0.180, 0.095),
            (0.095, 0.155),
        ),
        r_bind_matrix=(
            (0.000, 0.165),
            (0.165, 0.000),
        ),
        r_break_matrix=(
            (0.000, 0.185),
            (0.185, 0.000),
        ),
        p_bind_matrix=(
            (0.00, 0.92),
            (0.92, 0.00),
        ),
        p_break_matrix=(
            (0.00, 0.20),
            (0.20, 0.00),
        ),
        attraction_beta_matrix=(
            (0.00, 0.35),
            (0.35, 0.00),
        ),
    ),

    # ⑧ Mesoporous long-linker type (4-valent nodes + 2-valent spacers maintain large pores)
    "Mesoporous Network (Tetramer-Linker High-Porosity & High-Toughness)": replace(
        DEFAULT_SIM_CONFIG,
        run_name="mesoporous_tetramer_linker",
        n_particles=10000,
        box_size=3.80,
        steps=1800,
        quench_steps=1000,
        noise_init=0.030,
        noise_final=0.00005,
        core_min_degree=4,
        species_names=("Node4", "Spacer2"),
        species_fractions=(0.35, 0.65),
        max_bonds_per_species=(4, 2),
        mass_gain_per_species=(0.20, 0.05),
        r_excl_matrix=(
            (0.185, 0.100),
            (0.100, 0.155),
        ),
        r_bind_matrix=(
            (0.000, 0.165),
            (0.165, 0.000),
        ),
        r_break_matrix=(
            (0.000, 0.185),
            (0.185, 0.000),
        ),
        p_bind_matrix=(
            (0.00, 0.92),
            (0.92, 0.00),
        ),
        p_break_matrix=(
            (0.00, 0.22),
            (0.22, 0.00),
        ),
        attraction_beta_matrix=(
            (0.00, 0.34),
            (0.34, 0.00),
        ),
    ),
  # ⑨ Low-defect bulk gel (ρ=256, Capper 10%)
    # 適度な Capper(10%) 
    "DNA Nanostar [Optimal Bulk / Low-Defect] (Capper 10% / High Density)": replace(
        DEFAULT_SIM_CONFIG,
        run_name="dna_gel_optimal_bulk_cap10",
        n_particles=10000,
        box_size=3.39,
        steps=1500,
        quench_steps=900,
        species_names=("Tetramer", "Linker", "Capper"),
        species_fractions=(0.30, 0.60, 0.10),
        max_bonds_per_species=(4, 2, 1),
        core_min_degree=3,
        mass_gain_per_species=(0.15, 0.05, 0.05),
        r_excl_matrix=(
            (0.180, 0.100, 0.110),
            (0.100, 0.150, 0.140),
            (0.110, 0.140, 0.150),
        ),
        r_bind_matrix=(
            (0.000, 0.150, 0.155),
            (0.150, 0.000, 0.000),
            (0.155, 0.000, 0.000),
        ),
        r_break_matrix=(
            (0.000, 0.175, 0.180),
            (0.175, 0.000, 0.000),
            (0.180, 0.000, 0.000),
        ),
        p_bind_matrix=(
            (0.00, 0.85, 0.85),
            (0.85, 0.00, 0.00),
            (0.85, 0.00, 0.00),
        ),
        p_break_matrix=(
            (0.00, 0.30, 0.35),
            (0.30, 0.00, 0.00),
            (0.35, 0.00, 0.00),
        ),
        attraction_beta_matrix=(
            (0.00, 0.26, 0.24),
            (0.26, 0.00, 0.00),
            (0.24, 0.00, 0.00),
        ),
    ),

    # ⑩ High-porosity aerogel (ρ=150, Capper 7%)
    "DNA Nanostar [Porous Aerogel] (Capper 7% / Medium-Low Density)": replace(
        DEFAULT_SIM_CONFIG,
        run_name="dna_gel_porous_aerogel_cap07",
        n_particles=10000,
        box_size=4.05,
        steps=1600,
        quench_steps=1000,
        species_names=("Tetramer", "Linker", "Capper"),
        species_fractions=(0.31, 0.62, 0.07),
        max_bonds_per_species=(4, 2, 1),
        core_min_degree=3,
        mass_gain_per_species=(0.15, 0.05, 0.05),
        r_excl_matrix=(
            (0.180, 0.100, 0.110),
            (0.100, 0.150, 0.140),
            (0.110, 0.140, 0.150),
        ),
        r_bind_matrix=(
            (0.000, 0.150, 0.155),
            (0.150, 0.000, 0.000),
            (0.155, 0.000, 0.000),
        ),
        r_break_matrix=(
            (0.000, 0.175, 0.180),
            (0.175, 0.000, 0.000),
            (0.180, 0.000, 0.000),
        ),
        p_bind_matrix=(
            (0.00, 0.85, 0.85),
            (0.85, 0.00, 0.00),
            (0.85, 0.00, 0.00),
        ),
        p_break_matrix=(
            (0.00, 0.30, 0.35),
            (0.30, 0.00, 0.00),
            (0.35, 0.00, 0.00),
        ),
        attraction_beta_matrix=(
            (0.00, 0.26, 0.24),
            (0.26, 0.00, 0.00),
            (0.24, 0.00, 0.00),
        ),
    ),

    # ⑪ Sol-gel critical soft gel (ρ=91.7, Capper 10%)
    "DNA Nanostar [Critical Soft Gel] (Capper 10% / Low Density)": replace(
        DEFAULT_SIM_CONFIG,
        run_name="dna_gel_critical_soft_cap10",
        n_particles=10000,
        box_size=4.78,
        steps=1600,
        quench_steps=1000,
        species_names=("Tetramer", "Linker", "Capper"),
        species_fractions=(0.30, 0.60, 0.10),
        max_bonds_per_species=(4, 2, 1),
        core_min_degree=3,
        mass_gain_per_species=(0.15, 0.05, 0.05),
        r_excl_matrix=(
            (0.180, 0.100, 0.110),
            (0.100, 0.150, 0.140),
            (0.110, 0.140, 0.150),
        ),
        r_bind_matrix=(
            (0.000, 0.150, 0.155),
            (0.150, 0.000, 0.000),
            (0.155, 0.000, 0.000),
        ),
        r_break_matrix=(
            (0.000, 0.175, 0.180),
            (0.175, 0.000, 0.000),
            (0.180, 0.000, 0.000),
        ),
        p_bind_matrix=(
            (0.00, 0.85, 0.85),
            (0.85, 0.00, 0.00),
            (0.85, 0.00, 0.00),
        ),
        p_break_matrix=(
            (0.00, 0.30, 0.35),
            (0.30, 0.00, 0.00),
            (0.35, 0.00, 0.00),
        ),
        attraction_beta_matrix=(
            (0.00, 0.26, 0.24),
            (0.26, 0.00, 0.00),
            (0.24, 0.00, 0.00),
        ),
    ),

    # ⑫ [Control: High-density, high-defect brittle gel] (ρ=256, Capper 28%)
    # Control group at the same high density as ⑨, but fragmented and brittle with abundant 4-membered rings due to excess Capper
    "DNA Nanostar [Control: High-Defect Brittle] (Capper 28% / High Density)": replace(
        DEFAULT_SIM_CONFIG,
        run_name="dna_gel_brittle_defect_cap28",
        n_particles=10000,
        box_size=3.39,
        steps=1500,
        quench_steps=900,
        species_names=("Tetramer", "Linker", "Capper"),
        species_fractions=(0.24, 0.48, 0.28), 
        max_bonds_per_species=(4, 2, 1),
        core_min_degree=3,
        mass_gain_per_species=(0.15, 0.05, 0.05),
        r_excl_matrix=(
            (0.180, 0.100, 0.110),
            (0.100, 0.150, 0.140),
            (0.110, 0.140, 0.150),
        ),
        r_bind_matrix=(
            (0.000, 0.150, 0.155),
            (0.150, 0.000, 0.000),
            (0.155, 0.000, 0.000),
        ),
        r_break_matrix=(
            (0.000, 0.175, 0.180),
            (0.175, 0.000, 0.000),
            (0.180, 0.000, 0.000),
        ),
        p_bind_matrix=(
            (0.00, 0.85, 0.85),
            (0.85, 0.00, 0.00),
            (0.85, 0.00, 0.00),
        ),
        p_break_matrix=(
            (0.00, 0.30, 0.35),
            (0.30, 0.00, 0.00),
            (0.35, 0.00, 0.00),
        ),
        attraction_beta_matrix=(
            (0.00, 0.26, 0.24),
            (0.26, 0.00, 0.00),
            (0.24, 0.00, 0.00),
        ),
    ),
    # ⑬ Single-element metal crystal (FCC/HCP close-packed / high-frequency bond-rearrangement self-assembly)
    # Coordination number 12, high density, frequent bond swapping + slow cooling avoids amorphization and orders into a crystal lattice
    "Metal Crystal (Single-Element / FCC Close-Packed & High-Rate Rewiring)": replace(
        DEFAULT_SIM_CONFIG,
        run_name="metal_fcc_crystal",
        n_particles=8000,
        box_size=2.70,
        steps=2000,
        quench_steps=1600,
        noise_init=0.022,
        noise_final=0.0001,
        core_min_degree=12,
        species_names=("Cu",),
        species_fractions=(1.0,),
        max_bonds_per_species=(12,),
        mass_gain_per_species=(0.02,),
        r_excl_matrix=(
            (0.150,),
        ),
        r_bind_matrix=(
            (0.172,),
        ),
        r_break_matrix=(
            (0.180,),
        ),
        p_bind_matrix=(
            (0.95,),
        ),
        p_break_matrix=(
            (0.85,),
        ),
        attraction_beta_matrix=(
            (0.32,),
        ),
    ),
}


# =========================================================
# 2. Cooling Process Presets (Thermal History Parameters Only)
# =========================================================
COOLING_PRESETS: dict[str, dict[str, Any]] = {
    "Standard Quench": {
        "suffix": "quench",
        "steps": 800,
        "quench_steps": 100,
        "noise_init": 0.025,
        "noise_final": 0.0001,
    },
    "Moderate Cooling (For B2O3 & Ring Relaxation)": {
        "suffix": "mid_cool",
        "steps": 900,
        "quench_steps": 250,
        "noise_init": 0.025,
        "noise_final": 0.00005,
    },
    "Hyper-Quench (High-Defect Freezing)": {
        "suffix": "hyper_quench",
        "steps": 600,
        "quench_steps": 25,
        "noise_init": 0.040,
        "noise_final": 0.0001,
    },
    "Annealing (Slow Cooling / Network Development)": {
        "suffix": "annealed",
        "steps": 1500,
        "quench_steps": 1000,
        "noise_init": 0.025,
        "noise_final": 0.00005,
    },
}


def build_preset_config(material_name: str, cooling_name: str) -> SimulationConfig:
    """Combine material and cooling presets to build a SimulationConfig."""
    mat_cfg = MATERIAL_PRESETS[material_name]
    cool_params = COOLING_PRESETS[cooling_name].copy()
    suffix = cool_params.pop("suffix")

    base_name = (
        mat_cfg.run_name.replace("quenched_", "")
        .replace("_glass", "")
        .replace("_gel", "")
        .replace("glass", "")
    )
    combined_run_name = f"{base_name}_{suffix}"

    return replace(mat_cfg, run_name=combined_run_name, **cool_params)
