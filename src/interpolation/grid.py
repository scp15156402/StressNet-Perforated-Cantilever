#grid.py
import numpy as np


def create_grid(W, H, N=128):
    """
    Creates structured grid using pixel centers:
    x_ij = (i + 1/2) Δx
    """
    dx = W / N
    dy = H / N

    x = (np.arange(N) + 0.5) * dx
    y = (np.arange(N) + 0.5) * dy

    grid_x, grid_y = np.meshgrid(x, y)

    return grid_x, grid_y, dx, dy


def compute_epsilon(dx, dy):
    """
    ε = sqrt(dx^2 + dy^2) / 2
    """
    return np.sqrt(dx**2 + dy**2) / 2


def build_geometry_mask(holes, grid_x, grid_y, dx, dy, k=3):
    """
    Boundary-aware multi-hole mask.
    Vectorised over the full grid; supersampling only on boundary pixels.
    """
    N = grid_x.shape[0]
    mask = np.ones((N, N))
    epsilon = compute_epsilon(dx, dy)

    if not holes:
        return mask

    # --- pass 1: mark pixels clearly inside any hole ---
    for (xi, yi, r) in holes:
        d = np.sqrt((grid_x - xi)**2 + (grid_y - yi)**2)
        mask[d < r - epsilon] = 0

    # --- pass 2: find boundary band pixels still undecided ---
    undecided = np.zeros((N, N), dtype=bool)
    for (xi, yi, r) in holes:
        d = np.sqrt((grid_x - xi)**2 + (grid_y - yi)**2)
        undecided |= (np.abs(d - r) <= epsilon) & (mask == 1)

    # --- pass 3: supersampling only on boundary pixels ---
    bi, bj = np.where(undecided)

    for i, j in zip(bi, bj):
        x = grid_x[i, j]
        y = grid_y[i, j]
        inside_count = 0

        for p in range(k):
            for q in range(k):
                sx = x + (p + 0.5 - k / 2) * (dx / k)
                sy = y + (q + 0.5 - k / 2) * (dy / k)
                for (xi, yi, r) in holes:
                    if (sx - xi)**2 + (sy - yi)**2 <= r**2:
                        inside_count += 1
                        break

        mask[i, j] = 0 if inside_count / (k * k) >= 0.5 else 1

    return mask