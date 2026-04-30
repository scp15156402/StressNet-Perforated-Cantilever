#aspect_ratio.py
import numpy as np


def sample_aspect_ratio(
    sigma=0.35,
    alpha_min=0.5,
    alpha_max=2.0
):
    """
    Samples aspect ratio α = W/H using log-normal distribution
    """

    log_alpha = np.random.normal(0, sigma)
    alpha = np.exp(log_alpha)

    return np.clip(alpha, alpha_min, alpha_max)


def get_plate_dimensions(base_area=1.0):
    """
    Returns (W, H, α) such that area is preserved.

    Notes:
    - base_area defines the global physical scale of the problem
    - all geometric features (e.g., hole radii) scale relative to this
    """

    alpha = sample_aspect_ratio()

    H = np.sqrt(base_area / alpha)
    W = alpha * H

    return W, H, alpha