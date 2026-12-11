# app.py
from dataclasses import replace
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

from config import DEFAULT_ANALYSIS_CONFIG, DEFAULT_SIM_CONFIG, SimulationConfig
from presets import COOLING_PRESETS, MATERIAL_PRESETS, build_preset_config
from run_sim import main as run_simulation_main
from analysis.pipeline import run_post_analysis_and_plot
from analysis.export_vesta import build_cif_string


st.set_page_config(
    page_title="Glass Quench Simulator",
    layout="wide",
)

st.title("Glass Quench Simulator & Structural/Mechanical Analysis")

# ---------------------------------------------------------
# Sidebar: Run New Simulation
# ---------------------------------------------------------
with st.sidebar:
    st.header("1. New Simulation")

    def clear_dynamic_widget_keys():
        for k in list(st.session_state.keys()):
            if k.startswith(("sp_", "mat_")):
                del st.session_state[k]

    results_dir_sb = Path(DEFAULT_SIM_CONFIG.output_dir)
    results_dir_sb.mkdir(parents=True, exist_ok=True)
    saved_npz_files = sorted(
        results_dir_sb.glob("*.npz"), key=lambda p: p.stat().st_mtime, reverse=True
    )

    config_source = st.radio(
        "Load Base Configuration From",
        options=["Create from Preset", "Restore from Past Result (.npz)"],
        horizontal=True,
        key="config_source_mode",
        on_change=clear_dynamic_widget_keys,
    )

    if config_source == "Restore from Past Result (.npz)" and saved_npz_files:
        npz_names = [p.stem for p in saved_npz_files]
        selected_npz_name = st.selectbox(
            "Source Experiment Data (Newest First)",
            options=npz_names,
            index=0,
            key="restore_npz_selector",
            on_change=clear_dynamic_widget_keys,
        )
        base_cfg = SimulationConfig.from_npz(results_dir_sb / f"{selected_npz_name}.npz")
        base_cfg = base_cfg.with_run_name(f"{base_cfg.run_name}_rerun")
        source_id = f"npz_{selected_npz_name}"
        combo_key = source_id
    else:
        if config_source == "Restore from Past Result (.npz)":
            st.info("No saved .npz files found yet; using presets instead.")

        selected_material = st.selectbox(
            "Material / Composition Preset",
            options=list(MATERIAL_PRESETS.keys()),
            index=0,
            key="material_selector",
            on_change=clear_dynamic_widget_keys,
        )
        selected_cooling = st.selectbox(
            "Cooling Process Preset",
            options=list(COOLING_PRESETS.keys()),
            index=0,
            key="cooling_selector",
        )
        base_cfg = build_preset_config(selected_material, selected_cooling)
        source_id = f"preset_{selected_material}"
        combo_key = f"{selected_material}_{selected_cooling}"

    auto_name = st.checkbox("Auto-name with timestamp (prevent overwrite)", value=False)
    if auto_name:
        default_name = f"{base_cfg.run_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        run_name = st.text_input("Experiment Name", value=default_name)
    else:
        run_name = st.text_input(
            "Experiment Name",
            value=base_cfg.run_name,
            key=f"run_name_{combo_key}",
        )

    # --- Basic & Cooling Parameters ---
    with st.expander("Basic & Cooling Parameters", expanded=False):
        n_particles = st.number_input(
            "Total Particles (n_particles)",
            min_value=100,
            max_value=200000,
            value=base_cfg.n_particles,
            step=1000,
            key=f"n_particles_{source_id}",
        )
        box_size = st.number_input(
            "Box Size (box_size)",
            min_value=0.5,
            max_value=20.0,
            value=float(base_cfg.box_size),
            step=0.1,
            key=f"box_size_{source_id}",
        )
        steps = st.number_input(
            "Total Steps (steps)",
            min_value=50,
            max_value=20000,
            value=base_cfg.steps,
            step=100,
            key=f"steps_{combo_key}",
        )
        quench_steps = st.number_input(
            "Quench Steps (quench_steps)",
            min_value=10,
            max_value=10000,
            value=base_cfg.quench_steps,
            step=50,
            key=f"quench_steps_{combo_key}",
        )
        noise_init = st.number_input(
            "Initial Noise (noise_init)",
            min_value=0.0001,
            max_value=0.5000,
            value=float(base_cfg.noise_init),
            step=0.005,
            format="%.4f",
            key=f"noise_init_{combo_key}",
        )
        noise_final = st.number_input(
            "Final Noise (noise_final)",
            min_value=0.00001,
            max_value=0.1000,
            value=float(base_cfg.noise_final),
            step=0.0001,
            format="%.5f",
            key=f"noise_final_{combo_key}",
        )
        seed = st.number_input(
            "Random Seed (seed)",
            value=base_cfg.seed,
            step=1,
            key=f"seed_{source_id}",
        )

    # --- 2. Particle Species & Fractions (N-component) ---
    with st.expander("Particle Species & Fractions (N-component)", expanded=True):
        default_n = len(base_cfg.species_names)
        n_species = st.number_input(
            "Number of Species (N)",
            min_value=1,
            max_value=8,
            value=default_n,
            step=1,
            key=f"n_species_{source_id}",
        )

        species_names = []
        species_fractions = []
        max_bonds = []
        mass_gains = []

        for i in range(int(n_species)):
            st.markdown(f"**Component {i + 1}**")
            c1, c2 = st.columns(2)
            c3, c4 = st.columns(2)

            def_name = (
                base_cfg.species_names[i]
                if i < default_n
                else f"X{i + 1}"
            )
            def_frac = (
                float(base_cfg.species_fractions[i])
                if i < default_n
                else 0.05
            )
            def_bond = (
                int(base_cfg.max_bonds_per_species[i])
                if i < default_n
                else 2
            )
            def_mass = (
                float(base_cfg.mass_gain_per_species[i])
                if i < default_n
                else 0.05
            )

            name_val = c1.text_input(
                "Element Name", value=def_name, key=f"sp_name_{i}_{source_id}"
            )
            frac_val = c2.number_input(
                "Fraction",
                min_value=0.0,
                max_value=1.0,
                value=def_frac,
                step=0.05,
                format="%.3f",
                key=f"sp_frac_{i}_{source_id}",
            )
            bond_val = c3.number_input(
                "Max Bonds",
                min_value=1,
                max_value=12,
                value=def_bond,
                step=1,
                key=f"sp_bond_{i}_{source_id}",
            )
            mass_val = c4.number_input(
                "Mass Gain",
                min_value=0.001,
                max_value=1.0,
                value=def_mass,
                step=0.01,
                format="%.3f",
                key=f"sp_mass_{i}_{source_id}",
            )

            species_names.append(name_val.strip() or f"X{i + 1}")
            species_fractions.append(float(frac_val))
            max_bonds.append(int(bond_val))
            mass_gains.append(float(mass_val))

        frac_sum = sum(species_fractions)
        if np.isclose(frac_sum, 1.0):
            st.caption(f"Sum of fractions: **{frac_sum:.3f}** (OK)")
        else:
            st.warning(f"Sum of fractions is **{frac_sum:.3f}** (please adjust so the sum equals 1.000)")

    # --- 3. Interaction Matrices (N x N Tables) ---
    with st.expander("Interaction Matrices (N x N Tables)", expanded=False):
        st.caption("Matrices automatically expand as you increase the number of species. Double-click cells to edit.")

        def edit_matrix(label: str, default_mat: tuple) -> tuple[tuple[float, ...], ...]:
            st.markdown(f"**{label}**")
            n = int(n_species)
            mat = np.zeros((n, n), dtype=float)
            copy_n = min(n, len(default_mat))
            mat[:copy_n, :copy_n] = np.array(default_mat, dtype=float)[:copy_n, :copy_n]

            df = pd.DataFrame(mat, index=species_names, columns=species_names)
            edited_df = st.data_editor(
                df,
                key=f"mat_{label}_{n}_{source_id}",
                use_container_width=True,
            )
            return tuple(tuple(float(x) for x in row) for row in edited_df.to_numpy())

        r_excl_mat = edit_matrix("Exclusion Radius (r_excl)", base_cfg.r_excl_matrix)
        r_bind_mat = edit_matrix("Binding Distance (r_bind)", base_cfg.r_bind_matrix)
        r_break_mat = edit_matrix("Breaking Distance (r_break)", base_cfg.r_break_matrix)
        p_bind_mat = edit_matrix("Binding Probability (p_bind)", base_cfg.p_bind_matrix)
        p_break_mat = edit_matrix("Breaking Probability (p_break)", base_cfg.p_break_matrix)
        attr_beta_mat = edit_matrix("Attraction Coefficient (attraction_beta)", base_cfg.attraction_beta_matrix)

    auto_analyze = st.checkbox("Run analysis & plotting immediately after simulation", value=True)
    sim_with_mech = st.checkbox("Include mechanical test (compression test)", value=False, disabled=not auto_analyze)

    if st.button("Start Simulation", type="primary", use_container_width=True):
        if not run_name.strip():
            st.error("Please enter an experiment name.")
        elif len(set(species_names)) != len(species_names):
            st.error("Duplicate element names found. Please ensure all names are unique.")
        elif not np.isclose(sum(species_fractions), 1.0):
            st.error(f"Sum of fractions must equal 1.0 (current: {sum(species_fractions):.3f}).")
        else:
            sim_cfg = replace(
                base_cfg,
                run_name=run_name.strip(),
                n_particles=int(n_particles),
                box_size=float(box_size),
                steps=int(steps),
                quench_steps=int(quench_steps),
                noise_init=float(noise_init),
                noise_final=float(noise_final),
                seed=int(seed),
                species_names=tuple(species_names),
                species_fractions=tuple(species_fractions),
                max_bonds_per_species=tuple(max_bonds),
                mass_gain_per_species=tuple(mass_gains),
                r_excl_matrix=r_excl_mat,
                r_bind_matrix=r_bind_mat,
                r_break_matrix=r_break_mat,
                p_bind_matrix=p_bind_mat,
                p_break_matrix=p_break_mat,
                attraction_beta_matrix=attr_beta_mat,
            )
            progress_bar = st.progress(0.0, text="Preparing simulation...")

            def update_progress(ratio: float, message: str):
                progress_bar.progress(min(max(float(ratio), 0.0), 1.0), text=message)

            saved_path = run_simulation_main(sim_cfg, progress_callback=update_progress)
            progress_bar.empty()
            st.success(f"Saved successfully: `{saved_path}`")


            if auto_analyze:
                analysis_cfg = DEFAULT_ANALYSIS_CONFIG.with_run_name(
                    sim_cfg.run_name,
                    run_mechanics=sim_with_mech,
                )
                with st.spinner("Running structural/mechanical analysis and plotting..."):
                    res = run_post_analysis_and_plot(saved_path, analysis_cfg, show=False)
                st.session_state["last_result"] = res
                st.session_state["selected_run"] = sim_cfg.run_name

# ---------------------------------------------------------
# Main View: Select Saved Data, Analyze & Display Results
# ---------------------------------------------------------
st.header("2. Analysis & Results Viewer")

results_dir = Path(DEFAULT_SIM_CONFIG.output_dir)
results_dir.mkdir(parents=True, exist_ok=True)

npz_files = sorted(results_dir.glob("*.npz"), key=lambda p: p.stat().st_mtime, reverse=True)

if not npz_files:
    st.info(f"No result files (.npz) found in `{results_dir}/` yet. Please run a simulation from the left sidebar.")
else:
    run_names = [p.stem for p in npz_files]

    default_idx = 0
    if "selected_run" in st.session_state and st.session_state["selected_run"] in run_names:
        default_idx = run_names.index(st.session_state["selected_run"])

    col1, col2, col3 = st.columns([2.5, 1.2, 1.3])
    with col1:
        selected_name = st.selectbox("Target Experiment Data (Newest First)", run_names, index=default_idx)
    with col2:
        st.write("")
        run_mech_flag = st.checkbox("Include mechanical test", value=False)
    with col3:
        st.write("")
        analyze_clicked = st.button("Run Analysis & Re-plot", use_container_width=True)

    target_npz = results_dir / f"{selected_name}.npz"
    analysis_cfg = DEFAULT_ANALYSIS_CONFIG.with_run_name(selected_name, run_mechanics=run_mech_flag)

    if analyze_clicked:
        with st.spinner(f"Analyzing '{selected_name}'..."):
            res = run_post_analysis_and_plot(target_npz, analysis_cfg, show=False)
        st.session_state["last_result"] = res
        st.session_state["selected_run"] = selected_name

    # --- VESTA Scale Factor (Å conversion) ---
    v_col1, v_col2 = st.columns([1.2, 2.8])
    with v_col1:
        vesta_scale = st.number_input(
            "VESTA Scale Factor (Å conversion)",
            min_value=1.0,
            max_value=50.0,
            value=11.0,
            step=0.5,
            help="Scale factor to convert dimensionless coordinates to Ångströms (default 11.0 yields Si–O bond length ≈ 1.6 Å)",
        )
    with v_col2:
        st.write("")
        cif_data = build_cif_string(target_npz, length_scale=float(vesta_scale))
        st.download_button(
            label=f"Download VESTA 3D Structure ({selected_name}.cif)",
            data=cif_data,
            file_name=f"{selected_name}.cif",
            mime="chemical/x-cif",
            use_container_width=True,
        )

    if "last_result" in st.session_state and st.session_state.get("selected_run") == selected_name:
        res = st.session_state["last_result"]
        m1, m2, m3 = st.columns([2.2, 1.0, 1.0])

        deg_text = " / ".join(f"{k}: {v:.2f}" for k, v in res.mean_degrees.items())

        m1.metric("Mean Coordination Number", deg_text)
        m2.metric("Porosity", f"{res.porosity * 100:.2f}%")
        m3.metric("Largest Cluster Fraction", f"{res.largest_cluster_fraction * 100:.2f}%")

    # Display image files if they exist
    if analysis_cfg.image_path.exists():
        st.subheader("Structural Analysis Dashboard")
        st.image(str(analysis_cfg.image_path), use_container_width=True)
    else:
        st.warning("Analysis plots have not been generated yet. Please click 'Run Analysis & Re-plot'.")

    if analysis_cfg.mechanics_image_path.exists():
        st.subheader("Emergent Compression Test (Mechanical Response)")
        st.image(str(analysis_cfg.mechanics_image_path), use_container_width=True)

