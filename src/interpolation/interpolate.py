#interpolate.py
import numpy as np
from scipy.spatial import cKDTree


def interpolate_stress(nodes, stress, grid_x, grid_y, method="idw", k=4, p=2):
    """
    Interpolates FEM nodal stress onto structured grid.
    Fully batched — single KDTree query over all grid points.

    Parameters:
        nodes  : (M, 2)
        stress : (M, 3)
        method : 'nearest' or 'idw'

    Returns:
        stress_grid : (3, H, W)
    """
    tree = cKDTree(nodes)
    H, W = grid_x.shape

    # flatten all grid points into one batch
    points = np.column_stack([grid_x.ravel(), grid_y.ravel()])  # (H*W, 2)

    if method == "nearest":
        _, idxs = tree.query(points, k=1)
        sigma = stress[idxs]                                     # (H*W, 3)

    elif method == "idw":
        dists, idxs = tree.query(points, k=k)                   # (H*W, k)
        dists = np.maximum(dists, 1e-12)
        weights = 1.0 / (dists ** p)
        weights /= weights.sum(axis=1, keepdims=True)            # normalise
        sigma = (weights[:, :, None] * stress[idxs]).sum(axis=1) # (H*W, 3)

    stress_grid = sigma.reshape(H, W, 3).transpose(2, 0, 1)     # (3, H, W)

    return stress_grid


def apply_hole_mask(stress_grid, geometry_mask):
    """
    Zero out stress inside holes (geometry_mask == 0).
    Broadcasts over all 3 channels without a loop.

    Parameters:
        stress_grid   : (3, H, W)
        geometry_mask : (H, W)

    Returns:
        masked : (3, H, W)
    """
    return stress_grid * geometry_mask[np.newaxis, :, :]