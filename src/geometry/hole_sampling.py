#hole_sampling.py
import random
import numpy as np


def sample_radius(W, H, r_min=0.04, r_max=0.15):
    """
    Sample radius relative to plate size, drawn from one of three size bins
    (small, medium, large) chosen uniformly.
    """
    scale = min(W, H)
    third = (r_max - r_min) / 3

    bin_name = random.choice(["small", "medium", "large"])

    if bin_name == "small":
        lo, hi = r_min, r_min + third
    elif bin_name == "medium":
        lo, hi = r_min + third, r_min + 2 * third
    else:
        lo, hi = r_min + 2 * third, r_max

    return np.random.uniform(lo * scale, hi * scale)


def is_non_overlapping(x, y, r, holes, gap):
    """
    Ensures no overlap between holes (with safety gap)
    """
    for (xi, yi, ri) in holes:
        d = np.sqrt((x - xi)**2 + (y - yi)**2)
        if d <= (r + ri + gap):
            return False
    return True


def sample_single_hole(W, H, holes, max_attempts=100):
    """
    Sample one valid hole, constrained to the left half of the plate.
    Enforces mesh resolution requirement.
    """
    scale = min(W, H)
    margin = 0.02 * scale
    gap = 0.01 * scale

    h_mesh = min(W, H) / 100  # must match esize in solve_plate
    k = 2                      # resolution factor: hole must span at least k elements

    for _ in range(max_attempts):

        r = sample_radius(W, H)

        # --- mesh resolution check ---
        if r < k * h_mesh:
            continue

        # --- left-half constraint (eq. 12 in geometry doc) ---
        x = np.random.uniform(r + margin, (W / 2) - r - margin)
        y = np.random.uniform(r + margin, H - r - margin)

        if not is_non_overlapping(x, y, r, holes, gap):
            continue

        return (x, y, r)

    return None


def sample_holes(N, W, H):
    """
    Sample EXACTLY N holes with independent radii and positions.
    Raises error if placement fails.
    """
    holes = []
    attempts = 0
    max_total_attempts = 1000

    while len(holes) < N and attempts < max_total_attempts:

        hole = sample_single_hole(W, H, holes)

        if hole is not None:
            holes.append(hole)

        attempts += 1

    if len(holes) < N:
        raise RuntimeError(
            f"Could not place {N} holes (placed {len(holes)}). "
            "Try relaxing constraints."
        )

    return holes