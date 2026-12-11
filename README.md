# kinetic-network-glass-sim

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://kinetic-network-glass-sim-aaex4febyegfl3nfcj7pwx.streamlit.app)
> **Live Web App**: Try the interactive simulator directly in your browser without installation:  
> https://kinetic-network-glass-sim-aaex4febyegfl3nfcj7pwx.streamlit.app/
> **Tip for Cloud Users**: The app defaults to the lightweight **`Quick Web Demo`** preset ($N = 3,000$) so runs finish within seconds on Streamlit Community Cloud. If you switch to full-scale presets ($N = 8,000\text{–}10,000$), consider lowering `n_particles` to **2,000–5,000** (while scaling `box_size` proportionally) for fast browser responsiveness.
> 
A simulation and structural/mechanical analysis pipeline for glass transition and amorphous solid formation via rapid cooling (quench), utilizing multicomponent hard spheres and valency-limited reversible bond networks.
## Overview
Core Idea: Can realistic network glasses (SiO₂, B₂O₃) and colloidal gels emerge without explicit three-body angular potentials? This framework explores how steric hard-sphere exclusion and degree-dependent effective inertia alone govern structural arrest, medium-range ring

This framework models 3D network glass formation, patchy colloidal gels, and close-packed crystallization using Numba-accelerated (`@njit`) hard-sphere collision projection and cKDTree spatial partitioning paired with valency-limited reversible bond networks. Researchers can configure arbitrary $N$-component systems, apply custom thermal quench histories, export atomic coordinates to **VESTA (`.cif`)**, and evaluate structural arrest alongside emergent mechanical compression responses.

## Project Evolution: From 1D Toy Model to 3D Network Glasses

This framework evolved through three stages of conceptual simplification and dimensional expansion—exploring how glass transition and structural arrest emerge **without predefined interaction potentials**:

1. **Stage 1 — 1D Conceptual Toy Model (Origin of Emergent Inertia)**
   * **Repository:** [Axiomatic-Hierarchical-Generation (`Glass-Dynamics-toy-model`)](https://github.com/806ryom-debug/Axiomatic-Hierarchical-Generation/tree/Glass-Dynamics-toy-model)
   * **Core Idea:** Inspired by a "crowded train" collision metaphor, this 1D model demonstrated that merging clusters and pooling aggregate effective mass ($M$: $1 \to 2 \to 4 \to 8$) drives irreversible dynamic arrest purely from topological rules.

2. **Stage 2 — Minimal 3D Kinetic Glassification & Aging Bifurcation**
   * **Repository:** [minimal-3d-kinetic-glass](https://github.com/806ryom-debug/minimal-3d-kinetic-glass)
   * **Core Idea:** Extended the degree-dependent effective mass rule ($M_{\mathrm{eff}} = 1 + \alpha k$) into 3D space with hard-sphere exclusion, proving that cooling rate alone separates amorphous glass from close-packed crystals at identical density ($\phi \approx 48\%$), and validating aging bifurcation against a 2-variable mean-field ODE.

3. **Stage 3 — Multicomponent Network Glasses, Gels & Interactive App (This Repository)**
   * **Repository:** [kinetic-network-glass-sim](https://github.com/806ryom-debug/kinetic-network-glass-sim)
   * **Core Idea:** Generalized the framework to $N$-component valency-limited reversible networks, reproducing realistic tetrahedral angles in $\text{SiO}_2$ ($109.5^\circ$), trigonal planar $\text{B}_2\text{O}_3$ ($120^\circ$), patchy colloidal sol–gel phase diagrams, and emergent mechanical fracture responses.



## Sample Results & Visualizations

### 1. Ternary Oxide Glass: Soda-Silicate ($\text{SiO}_2\text{–Na}_2\text{O}$)
6-panel structural analysis (3D network, partial $g(r)$, bond angles, $Q^n$ speciation, ring statistics, and MSD arrest) alongside its emergent mechanical compression curve:

![Soda-Silicate Glass Structural Analysis](figures/soda_silicate_quench.png)
![Soda-Silicate Glass Mechanical Response](figures/soda_silicate_quench_mechanics.png)

### 2. Soft Matter Patchy Gel: DNA Nanostar Network
Self-assembly and fracture behavior of a 4-valent tetramer / 2-valent linker / 1-valent capper network:

![DNA Nanostar Gel Structural Analysis](figures/dna_optimal_bulk_cap10_quench_20261211_111623.png)
![DNA Nanostar Gel Mechanical Response](figures/dna_optimal_bulk_cap10_quench_20261211_111623_mechanics.png)

### 3. High-Porosity Truss Backbone: Silica Aerogel
Low-density, high-porosity percolating network and its stress–strain response:

![Silica Aerogel Structural Analysis](figures/silica_aerogel_high_strength_quench_20261206_214750.png)
![Silica Aerogel Mechanical Response](figures/silica_aerogel_high_strength_quench_20261206_214750_mechanics.png)

## Key Features

- **Multicomponent Kinetic Network Engine**: Supports $N$-component particle mixtures with customizable species fractions, maximum valencies (`max_bonds_per_species`), bond-dependent effective mass gain, and $N \times N$ interaction matrices (`r_excl`, `r_bind`, `r_break`, `p_bind`, `p_break`, `attraction_beta`).
- **Interactive Streamlit Dashboard (`app.py`)**: Configure compositions and interaction tables visually, restore parameters from past `.npz` outputs, run simulations with progress tracking, inspect structural/mechanical plots, and download VESTA `.cif` files.
- **Rich Material & Cooling Presets (`presets.py`)**: Includes 14 curated material presets (silicate, soda-silicate, borate, borosilicate, chalcogenide, silica/mesoporous aerogels, DNA nanostar patchy gels, and FCC metal crystals) and 4 thermal cooling schedules.
- **Interactive 3D Real-Time Sandbox (`realtime_demo.py`)**: A 30–60 FPS Pygame simulation allowing real-time heating, rapid quenching, material switching, 3D camera rotation, and interactive bond smashing.
- **Comprehensive Post-Analysis & VESTA Export**: Computes coordination distributions, porosity, largest percolating cluster fraction, radial distribution functions $g(r)$, mean squared displacement (MSD), uniaxial compression stress–strain behavior, and scaled `.cif` exports.

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com
   cd kinetic-network-glass-sim
   ```

2. Install dependencies (NumPy, SciPy, Numba, Pandas, Matplotlib, Streamlit, Pygame, etc.):
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Interactive Web Dashboard (Recommended)
Launch the Streamlit web interface to configure presets, edit $N \times N$ matrices, run analyses, and export VESTA `.cif` structures:
```bash
streamlit run app.py
```

### 2. Command-Line Simulation & Analysis
Run a simulation from the terminal (`run_sim.py`):
```bash
# Run with default configuration (quenched_SiO2glass)
python run_sim.py

# Specify a custom experiment name and run post-analysis + compression test immediately
python run_sim.py -n my_experiment --analyze --mechanics
```

| Flag | Description |
| :--- | :--- |
| `-n`, `--name` | Experiment name for saving/loading `results/<name>.npz` (default: `quenched_SiO2glass`) |
| `-a`, `--analyze` | Automatically run structural analysis and plotting after simulation finishes |
| `--mechanics` | Include the emergent uniaxial compression test during post-analysis |

Run standalone post-analysis on existing `.npz` data (`run_analysis.py`):
```bash
# Automatically analyze the most recent .npz file in results/
python run_analysis.py

# Analyze a specific experiment with mechanical testing enabled
python run_analysis.py -n my_experiment --mechanics
```

### 3. Real-Time 3D Interactive Demo
Launch the lightweight 1,200-particle Pygame sandbox to test network formation and fracture interactively:
```bash
python realtime_demo.py
```

- **Left Click (Hold)**: Smash particles and forcibly break local bonds
- **Right Drag**: Rotate 3D camera view
- **`[1]` / `[2]` / `[3]`**: Switch between Soda-Silicate Glass, DNA Nanostar Gel, and Metal Crystal
- **`[H]` / `[C]`**: Instant Heat (melt) / Instant Cool (quench)
- **`[UP]` / `[DOWN]`**: Gradually adjust thermal noise
- **`[R]`**: Reset simulation world

## Available Presets (`presets.py`)
- **Cloud Web Demo**: `Quick Web Demo: SiO2 Glass` ($N = 3,000$, constant-density fast configuration optimized for browser execution)

### Material & Composition Presets
- **Oxide & Chalcogenide Glasses**: `SiO2` (4-coordinated tetrahedral), `SiO2-Na2O` (soda-silicate), `B2O3` (3-coordinated trigonal planar), `SiO2-B2O3` (borosilicate), `GeSe2` (chalcogenide)
- **Aerogels & Mesoporous Networks**: `SiO2 Aerogel` (high-porosity truss backbone), `Mesoporous Network` (tetramer–spacer)
- **Soft Matter / Patchy Gels**: `DNA Nanostar` (standard, optimal bulk `Capper 10%`, porous aerogel `Capper 7%`, critical soft gel, and high-defect brittle control `Capper 28%`)
- **Crystalline Systems**: `Metal Crystal` (single-element 12-coordinated FCC close-packed with high-rate bond rewiring)

### Cooling Process Presets
- **Standard Quench** (`steps=800`, `quench_steps=100`)
- **Moderate Cooling** (`steps=900`, `quench_steps=250`)
- **Hyper-Quench** (`steps=600`, `quench_steps=25`)
- **Annealing** (`steps=1500`, `quench_steps=1000`)

## Project Structure

- `app.py` — Streamlit GUI for configuring $N$-component simulations, viewing dashboards, and downloading `.cif` files
- `config.py` & `presets.py` — Dataclass configurations (`SimulationConfig`, `AnalysisConfig`) and predefined material/cooling models
- `engine.py`, `kernels.py`, `geometry.py` — Time-stepped Langevin/overdamped dynamics, `@njit` hard-sphere collision resolution, reversible bond kinetics, and periodic boundary conditions
- `run_sim.py` & `run_analysis.py` — CLI entry points for batch simulations and post-processing
- `realtime_demo.py` — Interactive 3D Pygame physics sandbox
- `analysis/` — Post-processing pipeline, structural/mechanical metrics, plotting utilities, and VESTA `.cif` exporter
- `results/` & `figures/` — Output directories for compressed `.npz` trajectories and generated plots
## Structural & Mechanical Analysis (`analysis/`)

Running `run_analysis.py`, passing `--analyze` to `run_sim.py`, or using the Streamlit UI generates a **6-panel structural dashboard** (`results/<run_name>.png`) along with optional mechanical testing and crystallographic exports:

### 1. Six-Panel Structural Dashboard (`analysis/metrics.py`, `analysis/plots.py`)
- **3D Network Sub-Box**: Renders particles and covalent/reversible bonds within a cropped periodic sub-volume (`1.0³`) colored by species.
- **Partial Radial Distribution Functions $g_{\alpha\beta}(r)$**: Computes pair correlation histograms across all species combinations using `cKDTree` under 3D periodic boundary conditions.
- **Bond Angle Distributions**: Evaluates triplet angles (e.g., O–Si–O, Si–O–Si) to identify local coordination geometries such as tetrahedral ($109.5^\circ$) or trigonal planar order.
- **$Q^n$ Speciation**: Quantifies the fraction of network-forming cations bonded to $n$ bridging neighbors ($\text{degree} \ge 2$).
- **Medium-Range Ring Statistics**: Extracts shortest-cycle (primitive ring) size distributions (3- to 12-membered rings) via breadth-first search (BFS) edge removal.
- **Mean Squared Displacement $\text{MSD}(t)$**: Tracks dynamical arrest and plateau formation for both the overall system and high-coordination core nodes.
- **Macroscopic Topology Metrics**: Reports Monte Carlo void porosity and the largest percolating cluster fraction.

### 2. Emergent Mechanical Response (`analysis/mechanics.py`)
Enabled via `--mechanics` in the CLI or the **"Include mechanical test"** checkbox in `app.py`, this module evaluates elastic and fracture behavior (`results/<run_name>_mechanics.png`):
- **Central Balloon Expansion Test**: Places an expanding spherical membrane inside the relaxed network (anchored near the closest particle to avoid void lag) and measures radial repulsive stress combined with excess bond tensile energy.
- **Extracted Properties**: Automatically fits the linear elastic regime via sliding-window regression to report **Apparent Elastic Modulus ($E$)**, **Yield/Fracture Stress ($\sigma_y$)**, **Yield Strain ($\varepsilon_y$)**, **Fracture Toughness**, and **Broken Bond Fraction**.

### 3. VESTA 3D Crystallographic Export (`analysis/export_vesta.py`)
- Converts dimensionless simulation coordinates into scaled fractional unit-cell **CIF (`.cif`)** files (`P 1` symmetry) for external 3D visualization in **VESTA** (default scale factor `11.0` maps $\text{Si–O}$ bonds to $\approx 1.6\text{ \AA}$).
- Automatically maps coarse-grained soft-matter species (`Tetramer`, `Linker`, `Capper`, `Node4`, `Spacer2`) to standard element symbols (`C`, `N`, `H`).

## License

This project is licensed under the **MIT License**. See the `LICENSE` file for details.
