import os
import json
import torch
from tqdm import tqdm

from src.dataset.loader import get_dataloader
from src.model.unet import UNet
from src.model.loss import total_loss


def get_lambda(epoch, warmup_epochs, max_lambda):
    """
    Curriculum ramp: lambda_phys = 0 for warmup_epochs,
    then linearly increases to max_lambda.
    """
    if epoch < warmup_epochs:
        return 0.0
    progress = (epoch - warmup_epochs) / max(warmup_epochs, 1)
    return min(max_lambda, max_lambda * progress)


def train_model(
    data_dir,
    save_dir="outputs",
    epochs=50,
    batch_size=8,
    lr=1e-3,
    max_lambda_phys=0.1,
    warmup_epochs=20,
    device="cuda" if torch.cuda.is_available() else "cpu"
):
    os.makedirs(save_dir, exist_ok=True)

    model = UNet().to(device)

    train_loader = get_dataloader(data_dir, "train", batch_size, shuffle=True)
    val_loader   = get_dataloader(data_dir, "val",   batch_size, shuffle=False)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # LR scheduler: halve LR if val loss doesn't improve for 5 epochs
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, verbose=True
    )

    history = {
        "train_data_loss": [], "train_phys_loss": [], "train_total_loss": [],
        "val_data_loss":   [], "val_phys_loss":   [], "val_total_loss":   [],
        "lambda_phys":     [], "lr":               []
    }

    best_val_loss = float("inf")
    best_model_path = os.path.join(save_dir, "model_best.pth")

    for epoch in range(epochs):

        lambda_phys = get_lambda(epoch, warmup_epochs, max_lambda_phys)

        # --- Training ---
        model.train()
        t_data, t_phys, t_total = 0.0, 0.0, 0.0

        for x, y, W, H in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            x, y = x.to(device), y.to(device)
            dx = (W / 128).to(device)
            dy = (H / 128).to(device)

            pred = model(x)
            l_data, l_phys, l_total = total_loss(pred, y, dx, dy, lambda_phys)

            optimizer.zero_grad()
            l_total.backward()
            optimizer.step()

            t_data  += l_data.item()
            t_phys  += l_phys.item()
            t_total += l_total.item()

        n = len(train_loader)
        print(f"[Epoch {epoch+1}] Train — data: {t_data/n:.4f} | "
              f"phys: {t_phys/n:.4f} | total: {t_total/n:.4f} | λ: {lambda_phys:.4f}")

        # --- Validation ---
        model.eval()
        v_data, v_phys, v_total = 0.0, 0.0, 0.0

        with torch.no_grad():
            for x, y, W, H in val_loader:
                x, y = x.to(device), y.to(device)
                dx = (W / 128).to(device)
                dy = (H / 128).to(device)

                pred = model(x)
                l_data, l_phys, l_total = total_loss(pred, y, dx, dy, lambda_phys)

                v_data  += l_data.item()
                v_phys  += l_phys.item()
                v_total += l_total.item()

        m = len(val_loader)
        avg_val = v_total / m
        print(f"[Epoch {epoch+1}] Val   — data: {v_data/m:.4f} | "
              f"phys: {v_phys/m:.4f} | total: {avg_val:.4f}")

        # --- Scheduler step ---
        scheduler.step(avg_val)

        # --- Best model checkpoint ---
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(model.state_dict(), best_model_path)
            print(f"  → Best model saved (val loss: {best_val_loss:.4f})")

        # --- History ---
        history["train_data_loss"].append(t_data / n)
        history["train_phys_loss"].append(t_phys / n)
        history["train_total_loss"].append(t_total / n)
        history["val_data_loss"].append(v_data / m)
        history["val_phys_loss"].append(v_phys / m)
        history["val_total_loss"].append(v_total / m)
        history["lambda_phys"].append(lambda_phys)
        history["lr"].append(optimizer.param_groups[0]["lr"])

    # --- Save final model and history ---
    torch.save(model.state_dict(), os.path.join(save_dir, "model_final.pth"))
    with open(os.path.join(save_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=4)

    print(f"Training complete. Best val loss: {best_val_loss:.4f}")
    return model, history