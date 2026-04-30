import os
import shutil


def copy_if_exists(src, dst):
    if os.path.exists(src):
        shutil.copy(src, dst)
        print(f"  Copied: {os.path.basename(src)}")
    else:
        print(f"  Skipped (not found): {src}")


def export_kaggle(
    processed_dir="data/processed",
    demo_dir="data/demo",
    outputs_dir="outputs",
    docs_dir="Documentation",
    output_dir="data/kaggle_package"
):
    os.makedirs(output_dir, exist_ok=True)

    # --- FULL DATA ---
    print("\n[1/5] Packaging full dataset...")
    full_dir = os.path.join(output_dir, "full")
    os.makedirs(full_dir, exist_ok=True)

    for file in ["dataset.h5", "metadata.csv", "splits.json"]:
        copy_if_exists(
            os.path.join(processed_dir, file),
            os.path.join(full_dir, file)
        )

    # --- DEMO DATA ---
    print("\n[2/5] Packaging demo dataset...")
    demo_out = os.path.join(output_dir, "demo")
    os.makedirs(demo_out, exist_ok=True)

    for file in ["demo.h5", "metadata.csv", "splits.json"]:
        copy_if_exists(
            os.path.join(demo_dir, file),
            os.path.join(demo_out, file)
        )

    # --- MODEL ---
    print("\n[3/5] Packaging model weights...")
    model_dir = os.path.join(output_dir, "model")
    os.makedirs(model_dir, exist_ok=True)

    for file in ["model_best.pth", "model_final.pth", "history.json"]:
        copy_if_exists(
            os.path.join(outputs_dir, file),
            os.path.join(model_dir, file)
        )

    copy_if_exists(
        os.path.join(outputs_dir, "evaluation_results.json"),
        os.path.join(model_dir, "evaluation_results.json")
    )

    # --- SAMPLE VISUALIZATIONS ---
    print("\n[4/5] Packaging visualizations...")
    vis_src = os.path.join(outputs_dir, "visualizations")
    vis_dst = os.path.join(output_dir, "sample_visualizations")
    os.makedirs(vis_dst, exist_ok=True)

    if os.path.exists(vis_src):
        for fname in os.listdir(vis_src):
            copy_if_exists(
                os.path.join(vis_src, fname),
                os.path.join(vis_dst, fname)
            )
    else:
        print(f"  Skipped (not found): {vis_src}")

    # --- README ---
    print("\n[5/5] Packaging README...")
    copy_if_exists(
        os.path.join(docs_dir, "README.md"),
        os.path.join(output_dir, "README.md")
    )

    print(f"\nKaggle package created at: {output_dir}")
    print("Ready to upload.")


if __name__ == "__main__":
    export_kaggle()