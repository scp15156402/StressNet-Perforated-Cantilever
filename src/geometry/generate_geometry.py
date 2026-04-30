#generate_geometry.py
from src.geometry.aspect_ratio import get_plate_dimensions
from src.geometry.hole_sampling import sample_holes


def generate_geometry(N_holes, uid=None):
    """
    Returns parametric geometry:

    W, H
    holes = [(xi, yi, ri)]
    """

    # --- Step 1: plate dimensions ---
    W, H, alpha = get_plate_dimensions()

    # --- Step 2: hole sampling ---
    holes = sample_holes(N_holes, W, H)

    # --- Validation ---
    if len(holes) != N_holes:
        raise ValueError("Hole generation failed")

    # --- Step 3: package output ---
    geometry = {
        "uid": uid,
        "W": W,
        "H": H,
        "alpha": alpha,
        "num_holes": N_holes,
        "holes": holes
    }

    return geometry