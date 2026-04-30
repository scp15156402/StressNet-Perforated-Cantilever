import torch
import torch.nn.functional as F


def data_loss(pred, target):
    """MSE over all spatial locations and stress components."""
    return F.mse_loss(pred, target)


def physics_loss(pred, dx, dy):
    """
    Enforces equilibrium equations via central finite differences:
        r1 = d(sigma_xx)/dx + d(tau_xy)/dy = 0
        r2 = d(sigma_yy)/dy + d(tau_xy)/dx = 0

    dx, dy: tensors of shape (B,) — physical grid spacing per sample.
    Central differences reduce interior to (H-2) x (W-2).
    """
    sigma_xx = pred[:, 0]   # (B, H, W)
    sigma_yy = pred[:, 1]
    tau_xy   = pred[:, 2]

    # Reshape dx/dy for broadcasting: (B, 1, 1)
    dx = dx.view(-1, 1, 1)
    dy = dy.view(-1, 1, 1)

    # Central differences — results are (B, H, W-2) or (B, H-2, W)
    d_sxx_dx  = (sigma_xx[:, :,  2:] - sigma_xx[:, :,  :-2]) / (2 * dx)   # (B, H,   W-2)
    d_txy_dy  = (tau_xy  [:, 2:, : ] - tau_xy  [:, :-2, : ]) / (2 * dy)   # (B, H-2, W)
    d_syy_dy  = (sigma_yy[:, 2:, : ] - sigma_yy[:, :-2, : ]) / (2 * dy)   # (B, H-2, W)
    d_txy_dx  = (tau_xy  [:, :,  2:] - tau_xy  [:, :,  :-2]) / (2 * dx)   # (B, H,   W-2)

    # Trim to shared interior: (B, H-2, W-2)
    r1 = d_sxx_dx[:, 1:-1, :] + d_txy_dy[:, :, 1:-1]
    r2 = d_syy_dy[:, :, 1:-1] + d_txy_dx[:, 1:-1, :]

    return torch.mean(r1**2 + r2**2)


def total_loss(pred, target, dx=None, dy=None, lambda_phys=0.0):
    """
    Combined data + physics loss.
    dx, dy required only when lambda_phys > 0.
    """
    l_data = data_loss(pred, target)

    if lambda_phys > 0.0 and dx is not None and dy is not None:
        l_phys = physics_loss(pred, dx, dy)
        return l_data, l_phys, l_data + lambda_phys * l_phys

    return l_data, torch.tensor(0.0), l_data