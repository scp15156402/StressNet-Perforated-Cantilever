import os
import json
import signal
import time
import ctypes
import h5py
import numpy as np
import pandas as pd
import psutil
from tqdm import tqdm

from ansys.mapdl.core import launch_mapdl

from src.geometry.generate_geometry import generate_geometry
from src.apdl.dispatcher import solve_geometry
from src.interpolation.grid import create_grid, build_geometry_mask
from src.interpolation.interpolate import interpolate_stress, apply_hole_mask


# --- Class schedule ---
CLASS_SCHEDULE = [
    (0,        500),
    (1,       2000),
    (2,       2000),
    (3,       2000),
    ("multi", 4500),
]

TOTAL_BASE_SAMPLES = sum(c for _, c in CLASS_SCHEDULE)   # 11,000
TOTAL_SAMPLES      = TOTAL_BASE_SAMPLES * 2               # 22,000 with augmentation

RAW_GEOM_DIR   = "data/raw/geometry"
RAW_STRESS_DIR = "data/raw/stress"
PROCESSED_DIR  = "data/processed"

MAX_RETRIES    = 3
RETRY_DELAY    = 5   # seconds between retries


# ---------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------

def sample_multi_hole_count(mu=4, sigma=1.5):
    while True:
        n = int(np.round(np.random.normal(mu, sigma)))
        if 4 <= n <= 8:
            return n


def load_checkpoint(processed_dir):
    path = os.path.join(processed_dir, "checkpoint.json")
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return {"last_completed_idx": -1, "completed_uids": []}


def save_checkpoint(processed_dir, global_idx, completed_uids):
    path = os.path.join(processed_dir, "checkpoint.json")
    with open(path, "w") as f:
        json.dump({
            "last_completed_idx": global_idx,
            "completed_uids":     list(completed_uids)
        }, f, indent=4)


def reflect_holes(holes, W):
    """Reflect hole centres about vertical centreline: x_new = W - xi."""
    return [(W - xi, yi, r) for (xi, yi, r) in holes]


def validate_sample(h5f, uid, grid_size=128):
    """Verify written sample has correct shape and no NaNs."""
    x = h5f["X"][uid][:]
    y = h5f["Y"][uid][:]
    assert x.shape == (grid_size, grid_size),    f"X shape wrong for {uid}"
    assert y.shape == (3, grid_size, grid_size), f"Y shape wrong for {uid}"
    assert not np.isnan(x).any(),                f"NaN in X for {uid}"
    assert not np.isnan(y).any(),                f"NaN in Y for {uid}"


def save_sample(uid, geom_mask, stress_grid, geom, N_holes,
                h5f, metadata_rows, meta_path, done_uids, global_idx):
    """Write one sample to HDF5 and metadata, validate immediately."""
    h5f["X"].create_dataset(uid, data=geom_mask.astype(np.float32),
                            compression="gzip")
    h5f["Y"].create_dataset(uid, data=stress_grid.astype(np.float32),
                            compression="gzip")

    validate_sample(h5f, uid)

    metadata_rows.append({
        "uid":       uid,
        "W":         geom["W"],
        "H":         geom["H"],
        "alpha":     geom["alpha"],
        "num_holes": N_holes,
        "holes":     str(geom["holes"]),
        "split":     ""
    })

    # Flush metadata immediately — never out of sync
    pd.DataFrame(metadata_rows).to_csv(meta_path, index=False)

    done_uids.add(uid)
    save_checkpoint(PROCESSED_DIR, global_idx, done_uids)


def kill_mapdl_processes():
    """Kill any lingering MAPDL processes to prevent memory/process leak."""
    for proc in psutil.process_iter(["name"]):
        try:
            if "mapdl" in proc.info["name"].lower():
                proc.kill()
        except Exception:
            pass


def prevent_sleep():
    """Tell Windows not to sleep while script is running."""
    ctypes.windll.kernel32.SetThreadExecutionState(
        0x80000000 |   # ES_CONTINUOUS
        0x00000001     # ES_SYSTEM_REQUIRED
    )


def restore_sleep():
    """Restore normal Windows sleep behaviour."""
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def launch_mapdl_with_retry():
    """Launch MAPDL instance with retries on failure."""
    for attempt in range(MAX_RETRIES):
        try:
            kill_mapdl_processes()
            time.sleep(2)
            mapdl = launch_mapdl()
            tqdm.write("  MAPDL instance launched successfully.")
            return mapdl
        except Exception as e:
            tqdm.write(f"  MAPDL launch attempt {attempt+1} failed: {e}")
            if attempt == MAX_RETRIES - 1:
                raise RuntimeError("Could not launch MAPDL after "
                                   f"{MAX_RETRIES} attempts.")
            time.sleep(RETRY_DELAY)


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------

def build_dataset(grid_size=128):

    os.makedirs(RAW_GEOM_DIR,   exist_ok=True)
    os.makedirs(RAW_STRESS_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DIR,  exist_ok=True)

    # --- Prevent laptop sleep ---
    prevent_sleep()

    # --- Resume support ---
    checkpoint   = load_checkpoint(PROCESSED_DIR)
    last_idx     = checkpoint["last_completed_idx"]
    done_uids    = set(checkpoint["completed_uids"])
    already_done = len(done_uids)
    remaining    = TOTAL_SAMPLES - already_done

    print(f"\n{'='*55}")
    print(f"  Stress Field Dataset Builder")
    print(f"{'='*55}")
    print(f"  Total samples (base + augmented) : {TOTAL_SAMPLES:,}")
    print(f"  Already completed                : {already_done:,}")
    print(f"  Remaining                        : {remaining:,}")
    print(f"{'='*55}\n")

    # --- Load existing metadata ---
    meta_path = os.path.join(PROCESSED_DIR, "metadata.csv")
    if os.path.exists(meta_path) and already_done > 0:
        metadata_rows = pd.read_csv(meta_path).to_dict("records")
    else:
        metadata_rows = []

    # --- Interrupt handler ---
    interrupted = {"flag": False}

    def handle_interrupt(sig, frame):
        tqdm.write("\n\nInterrupt received — saving and exiting cleanly...")
        interrupted["flag"] = True

    signal.signal(signal.SIGINT,  handle_interrupt)
    signal.signal(signal.SIGTERM, handle_interrupt)

    # --- Launch single persistent MAPDL instance ---
    mapdl = launch_mapdl_with_retry()

    # --- Open HDF5 in append mode ---
    h5_path = os.path.join(PROCESSED_DIR, "dataset.h5")

    with h5py.File(h5_path, "a") as h5f:
        if "X" not in h5f:
            h5f.create_group("X")
        if "Y" not in h5f:
            h5f.create_group("Y")

        global_idx = 0
        success    = 0
        failed     = 0
        start_time = time.time()

        master_bar = tqdm(
            total=TOTAL_SAMPLES,
            initial=already_done,
            desc="Total progress",
            unit="sample",
            colour="green",
            position=0,
            leave=True
        )

        for class_id, count in CLASS_SCHEDULE:

            class_bar = tqdm(
                total=count,
                desc=f"  Class {str(class_id):>5}",
                unit="sample",
                position=1,
                leave=False
            )

            for _ in range(count):

                if interrupted["flag"]:
                    break

                N_holes  = sample_multi_hole_count() if class_id == "multi" else class_id
                uid_base = f"{N_holes}_{global_idx:05d}_0"
                uid_aug  = f"{N_holes}_{global_idx:05d}_1"

                # Skip if both already done
                if uid_base in done_uids and uid_aug in done_uids:
                    global_idx += 1
                    class_bar.update(1)
                    master_bar.update(2)
                    continue

                solved = False

                for attempt in range(MAX_RETRIES):
                    try:
                        # --- Geometry ---
                        geom  = generate_geometry(N_holes, uid=uid_base)
                        W, H  = geom["W"], geom["H"]
                        holes = geom["holes"]

                        # --- Save raw geometry ---
                        np.savez(
                            os.path.join(RAW_GEOM_DIR, f"g_{uid_base}.npz"),
                            W=W, H=H,
                            alpha=geom["alpha"],
                            num_holes=N_holes,
                            holes=np.array(holes, dtype=object)
                        )

                        # --- FEM (single MAPDL instance, reused) ---
                        nodes, stress_raw = solve_geometry(mapdl, geom)

                        # --- Save raw stress ---
                        np.savez(
                            os.path.join(RAW_STRESS_DIR, f"s_{uid_base}.npz"),
                            nodes=nodes,
                            stress=stress_raw
                        )

                        # --- Grid ---
                        grid_x, grid_y, dx, dy = create_grid(W, H, grid_size)

                        # --- Original sample (_0) ---
                        if uid_base not in done_uids:
                            geom_mask   = build_geometry_mask(
                                holes, grid_x, grid_y, dx, dy)
                            stress_grid = interpolate_stress(
                                nodes, stress_raw, grid_x, grid_y, method="idw")
                            stress_grid = apply_hole_mask(stress_grid, geom_mask)

                            save_sample(
                                uid_base, geom_mask, stress_grid, geom,
                                N_holes, h5f, metadata_rows, meta_path,
                                done_uids, global_idx
                            )
                            master_bar.update(1)
                            success += 1

                        # --- Augmented sample (_1) ---
                        if uid_aug not in done_uids:
                            holes_aug     = reflect_holes(holes, W)
                            geom_mask_aug = build_geometry_mask(
                                holes_aug, grid_x, grid_y, dx, dy)

                            # Flip stress field horizontally
                            stress_grid_aug        = np.flip(stress_grid, axis=2).copy()
                            stress_grid_aug[2]     = -stress_grid_aug[2]  # tau_xy sign flip
                            stress_grid_aug        = apply_hole_mask(
                                stress_grid_aug, geom_mask_aug)

                            # Save reflected raw geometry
                            np.savez(
                                os.path.join(RAW_GEOM_DIR, f"g_{uid_aug}.npz"),
                                W=W, H=H,
                                alpha=geom["alpha"],
                                num_holes=N_holes,
                                holes=np.array(holes_aug, dtype=object)
                            )

                            geom_aug = {**geom, "holes": holes_aug, "uid": uid_aug}

                            save_sample(
                                uid_aug, geom_mask_aug, stress_grid_aug, geom_aug,
                                N_holes, h5f, metadata_rows, meta_path,
                                done_uids, global_idx
                            )
                            master_bar.update(1)
                            success += 1

                        solved = True
                        break  # success — exit retry loop

                    except Exception as e:
                        tqdm.write(
                            f"\n  Attempt {attempt+1}/{MAX_RETRIES} "
                            f"failed for {uid_base}: {e}"
                        )
                        if attempt < MAX_RETRIES - 1:
                            tqdm.write(
                                f"  Relaunching MAPDL and retrying in "
                                f"{RETRY_DELAY}s...")
                            try:
                                mapdl.exit()
                            except Exception:
                                pass
                            kill_mapdl_processes()
                            time.sleep(RETRY_DELAY)
                            mapdl = launch_mapdl_with_retry()

                if not solved:
                    failed += 1
                    tqdm.write(f"  Permanently failed: {uid_base} — skipping.")

                # --- Update ETA ---
                elapsed  = time.time() - start_time
                done_now = success
                if done_now > 0:
                    rate    = done_now / elapsed
                    eta     = max(0, (remaining - done_now) / rate)
                    eta_str = time.strftime("%H:%M:%S", time.gmtime(eta))
                    rate_str = f"{rate:.2f}/s"
                else:
                    eta_str  = "--:--:--"
                    rate_str = "—"

                master_bar.set_postfix({
                    "done":   f"{already_done + success:,}/{TOTAL_SAMPLES:,}",
                    "failed": failed,
                    "ETA":    eta_str,
                    "rate":   rate_str
                })

                global_idx    += 1
                class_bar.update(1)

            class_bar.close()

            if interrupted["flag"]:
                break

        master_bar.close()

    # --- Shutdown MAPDL cleanly ---
    try:
        mapdl.exit()
    except Exception:
        pass
    kill_mapdl_processes()

    # --- Restore sleep ---
    restore_sleep()

    # --- Final summary ---
    elapsed_total = time.time() - start_time
    elapsed_str   = time.strftime("%H:%M:%S", time.gmtime(elapsed_total))

    print(f"\n{'='*55}")
    print(f"  Build complete")
    print(f"  Successful : {already_done + success:,} / {TOTAL_SAMPLES:,}")
    print(f"  Failed     : {failed:,}")
    print(f"  Total time : {elapsed_str}")
    print(f"{'='*55}\n")

    # --- Write completion flag ---
    with open(os.path.join(PROCESSED_DIR, "BUILD_COMPLETE.txt"), "w") as f:
        f.write(f"Completed : {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Samples   : {already_done + success:,} / {TOTAL_SAMPLES:,}\n")
        f.write(f"Failed    : {failed:,}\n")
        f.write(f"Time      : {elapsed_str}\n")

    if interrupted["flag"]:
        print("Run the script again to resume.\n")