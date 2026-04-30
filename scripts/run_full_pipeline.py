import argparse

from src.dataset.build_dataset import build_dataset
from src.dataset.split_dataset import split_dataset
from src.dataset.create_demo_dataset import create_demo_dataset
from src.model.train import train_model
from src.model.evaluate import evaluate_model
from scripts.export_kaggle import export_kaggle


PROCESSED_DIR = "data/processed"
DEMO_DIR      = "data/demo"
OUTPUTS_DIR   = "outputs"


def run_full_pipeline():
    print("\n=== FULL PIPELINE ===")

    print("\n[1/5] Building dataset...")
    build_dataset()                          # no num_samples — schedule is internal

    print("\n[2/5] Splitting dataset...")
    split_dataset(processed_dir=PROCESSED_DIR)

    print("\n[3/5] Creating demo subset...")
    create_demo_dataset(
        processed_dir=PROCESSED_DIR,
        demo_dir=DEMO_DIR
    )

    print("\n[4/5] Training model...")
    train_model(
        data_dir=PROCESSED_DIR,
        save_dir=OUTPUTS_DIR,
        epochs=50,
        batch_size=8,
        lr=1e-3,
        max_lambda_phys=0.1,
        warmup_epochs=20
    )

    print("\n[5/5] Evaluating model...")
    evaluate_model(
        data_dir=PROCESSED_DIR,
        model_path=f"{OUTPUTS_DIR}/model_best.pth",
        save_dir=OUTPUTS_DIR
    )

    print("\n=== PIPELINE COMPLETE ===")


def run_demo_pipeline():
    print("\n=== DEMO PIPELINE ===")

    print("\n[1/3] Creating demo subset...")
    create_demo_dataset(
        processed_dir=PROCESSED_DIR,
        demo_dir=DEMO_DIR
    )

    print("\n[2/3] Training on demo...")
    train_model(
        data_dir=DEMO_DIR,
        save_dir=OUTPUTS_DIR,
        epochs=20,
        batch_size=8,
        lr=1e-3,
        max_lambda_phys=0.1,
        warmup_epochs=10
    )

    print("\n[3/3] Evaluating on demo...")
    evaluate_model(
        data_dir=DEMO_DIR,
        model_path=f"{OUTPUTS_DIR}/model_best.pth",
        save_dir=OUTPUTS_DIR
    )

    print("\n=== DEMO PIPELINE COMPLETE ===")


def run_train_only():
    print("\n=== TRAIN ONLY ===")
    train_model(
        data_dir=PROCESSED_DIR,
        save_dir=OUTPUTS_DIR,
        epochs=50,
        batch_size=8,
        lr=1e-3,
        max_lambda_phys=0.1,
        warmup_epochs=20
    )


def run_eval_only():
    print("\n=== EVALUATE ONLY ===")
    evaluate_model(
        data_dir=PROCESSED_DIR,
        model_path=f"{OUTPUTS_DIR}/model_best.pth",
        save_dir=OUTPUTS_DIR
    )


def run_export():
    print("\n=== EXPORT TO KAGGLE ===")
    export_kaggle(
        processed_dir=PROCESSED_DIR,
        demo_dir=DEMO_DIR,
        outputs_dir=OUTPUTS_DIR
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stress field prediction pipeline")
    parser.add_argument(
        "--mode",
        type=str,
        default="full",
        choices=["full", "demo", "train_only", "eval_only", "export"],
    )
    args = parser.parse_args()

    modes = {
        "full":       run_full_pipeline,
        "demo":       run_demo_pipeline,
        "train_only": run_train_only,
        "eval_only":  run_eval_only,
        "export":     run_export,
    }

    modes[args.mode]()