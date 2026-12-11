# analysis/export_vesta.py
from pathlib import Path
import numpy as np

# Map virtual particles (e.g., DNA nanostars, mesoporous nodes) to real element symbols recognized by VESTA
ELEMENT_FALLBACK_MAP: dict[str, str] = {
    "Tetramer": "C",
    "Node4": "C",
    "Linker": "N",
    "Spacer2": "N",
    "Capper": "H",
}


def build_cif_string(
    npz_path: str | Path,
    length_scale: float = 11.0,
) -> str:
    """Generate unit-cell CIF text from an .npz file.
    length_scale: Scale factor to convert dimensionless coordinates to Ångströms (default 11.0 yields Si-O ≈ 1.6 Å).
    """
    path = Path(npz_path)

    with np.load(path) as data:
        pos = data["final_positions"]
        species = data["species"]
        species_names = [str(s) for s in data["species_names"]]
        box_size = float(data["box_size"])

    cell_length = box_size * length_scale
    frac_coords = np.mod(pos, box_size) / box_size

    # Normalize element symbols (convert unregistered long names to dummy element 'C')
    mapped_symbols = [
        ELEMENT_FALLBACK_MAP.get(name, name if len(name) <= 2 else "C")
        for name in species_names
    ]

    header = [
        f"data_{path.stem}",
        f"_cell_length_a    {cell_length:.6f}",
        f"_cell_length_b    {cell_length:.6f}",
        f"_cell_length_c    {cell_length:.6f}",
        "_cell_angle_alpha 90.000000",
        "_cell_angle_beta  90.000000",
        "_cell_angle_gamma 90.000000",
        "_symmetry_space_group_name_H-M 'P 1'",
        "_symmetry_Int_Tables_number 1",
        "loop_",
        "  _atom_site_label",
        "  _atom_site_type_symbol",
        "  _atom_site_fract_x",
        "  _atom_site_fract_y",
        "  _atom_site_fract_z",
    ]

    atom_lines = [
        f"  {mapped_symbols[int(sp_id)]}{idx}  {mapped_symbols[int(sp_id)]}  "
        f"{fx:.6f}  {fy:.6f}  {fz:.6f}"
        for idx, (sp_id, (fx, fy, fz)) in enumerate(zip(species, frac_coords), start=1)
    ]

    return "\n".join(header + atom_lines) + "\n"


def export_npz_to_cif(
    npz_path: str | Path,
    output_cif_path: str | Path | None = None,
    length_scale: float = 11.0,
) -> Path:
    """Save CIF text to a file and return the destination path."""
    npz_path = Path(npz_path)
    out_path = Path(output_cif_path) if output_cif_path else npz_path.with_suffix(".cif")
    cif_text = build_cif_string(npz_path, length_scale=length_scale)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(cif_text, encoding="utf-8")
    return out_path
