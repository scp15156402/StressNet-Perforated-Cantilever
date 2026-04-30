import os
import json
import torch
import numpy as np

from src.dataset.loader import get_dataloader
from src.model.unet import UNet


def evaluate_model(
    data_dir,
    model_path="outputs/model_best.pth",
    save_dir="outputs",
    device="cuda" if torch.cuda.is_available() else "cpu"
):
    os.makedirs(save_dir, exist_ok=True)

    model = UNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    loader = get_dataloader(data_dir, "test", batch_size=1, shuffle=False)

    # Per-sample accumulators
    mae_total  = []
    rel_total  = []

    # Per-channel accumulators: [sigma_xx, sigma_yy, tau_xy]
    mae_ch  = [[], [], []]
    rel_ch  = [[], [], []]

    channel_names = ["sigma_xx", "sigma_yy", "tau_xy"]

    with torch.no_grad():
        for x, y, W, H in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)

            # --- Overall MAE ---
            mae_total.append(torch.mean(torch.abs(pred - y)).item())

            # --- Overall relative error ---
            rel_total.append(
                (torch.norm(pred - y) / (torch.norm(y) + 1e-8)).item()
            )

            # --- Per-channel ---
            for c in range(3):
                mae_ch[c].append(
                    torch.mean(torch.abs(pred[:, c] - y[:, c])).item()
                )
                rel_ch[c].append(
                    (torch.norm(pred[:, c] - y[:, c]) /
                     (torch.norm(y[:, c]) + 1e-8)).item()
                )

    results = {
        "overall": {
            "mae":       float(np.mean(mae_total)),
            "rel_error": float(np.mean(rel_total))
        },
        "per_channel": {
            channel_names[c]: {
                "mae":       float(np.mean(mae_ch[c])),
                "rel_error": float(np.mean(rel_ch[c]))
            }
            for c in range(3)
        }
    }

    # --- Print ---
    print(f"\nOverall MAE:           {results['overall']['mae']:.6f}")
    print(f"Overall Relative Error: {results['overall']['rel_error']:.6f}")
    for name in channel_names:
        r = results["per_channel"][name]
        print(f"  {name:12s} — MAE: {r['mae']:.6f} | Rel: {r['rel_error']:.6f}")

    # --- Save ---
    out_path = os.path.join(save_dir, "evaluation_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=4)
    print(f"\nResults saved to {out_path}")

    return results