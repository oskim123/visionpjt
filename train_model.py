import argparse
from pathlib import Path

from model import DEFAULT_DATA_DIR, DEFAULT_MODEL_PATH, train_model


def main():
    parser = argparse.ArgumentParser(description="Train the normal/defect image classifier.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()

    metadata = train_model(args.data_dir, args.model_path)
    print(f"Model saved to: {args.model_path}")
    print(f"Training images: {metadata['image_count']}")
    print(f"Normal / defect: {metadata['normal_count']} / {metadata['defect_count']}")
    print("Group-separated validation:")
    for metric, value in metadata["validation"].items():
        if isinstance(value, float):
            print(f"  {metric}: {value:.3f}")
        else:
            print(f"  {metric}: {value}")


if __name__ == "__main__":
    main()
