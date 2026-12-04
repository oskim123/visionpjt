from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from preprocessing import PREPROCESSING_VERSION, extract_features, preprocessing_spec

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "KolektorSDD"
MODEL_PATH = PROJECT_ROOT / "models" / "kolektor_logistic_hog.joblib"
SEED = 42
MODEL_VERSION = "kolektor-logreg-hog-v1"


def _relative_path(path: Path, project_root: Path) -> str:
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError as error:
        raise ValueError(f"Dataset path must be inside the project: {path}") from error


def build_dataset_index(
    data_dir: Path = DEFAULT_DATA_DIR, project_root: Path = PROJECT_ROOT
) -> list[dict]:
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    images = sorted(data_dir.rglob("*.jpg"))
    masks = sorted(data_dir.rglob("*_label.bmp"))
    image_by_key = {(path.parent, path.stem): path for path in images}
    mask_by_key = {
        (path.parent, path.name.removesuffix("_label.bmp")): path for path in masks
    }

    if len(image_by_key) != len(images) or len(mask_by_key) != len(masks):
        raise ValueError("Duplicate image or mask keys were found.")
    if image_by_key.keys() != mask_by_key.keys():
        missing_masks = sorted(str(image_by_key[key]) for key in image_by_key.keys() - mask_by_key.keys())
        missing_images = sorted(str(mask_by_key[key]) for key in mask_by_key.keys() - image_by_key.keys())
        raise ValueError(
            f"Image/mask pairs do not match. Missing masks: {missing_masks}; "
            f"missing images: {missing_images}"
        )

    records = []
    for key in sorted(image_by_key, key=lambda item: (str(item[0]), item[1])):
        image_path = image_by_key[key]
        mask_path = mask_by_key[key]
        group = image_path.parent.name
        if len(group) != 5 or not group.startswith("kos") or not group[3:].isdigit():
            raise ValueError(f"Unexpected part group folder: {group}")

        with Image.open(image_path) as image:
            image_size = image.size
        with Image.open(mask_path) as mask:
            mask_size = mask.size
            mask_pixels = np.asarray(mask.convert("L"))
        if image_size != mask_size:
            raise ValueError(
                f"Image/mask dimensions differ for {image_path}: "
                f"{image_size} vs {mask_size}"
            )

        records.append(
            {
                "image_path": _relative_path(image_path, project_root),
                "mask_path": _relative_path(mask_path, project_root),
                "label": int(np.any(mask_pixels > 0)),
                "group": group,
            }
        )

    if not records:
        raise ValueError(f"No JPG/mask pairs found under {data_dir}")
    if {record["label"] for record in records} != {0, 1}:
        raise ValueError("The dataset must contain both normal and defective images.")
    return records


def _write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def split_by_group(records: list[dict], seed: int = SEED) -> dict[str, list[int]]:
    labels = np.asarray([record["label"] for record in records], dtype=np.int32)
    groups = np.asarray([record["group"] for record in records])
    all_indices = np.arange(len(records))

    development_indices, test_indices = next(
        GroupShuffleSplit(n_splits=1, test_size=0.16, random_state=seed).split(
            all_indices, labels, groups
        )
    )
    train_relative, validation_relative = next(
        GroupShuffleSplit(n_splits=1, test_size=1 / 6, random_state=seed + 1).split(
            development_indices,
            labels[development_indices],
            groups[development_indices],
        )
    )
    split_indices = {
        "train": development_indices[train_relative].tolist(),
        "validation": development_indices[validation_relative].tolist(),
        "test": test_indices.tolist(),
    }

    split_groups = {
        split: {records[index]["group"] for index in indices}
        for split, indices in split_indices.items()
    }
    if (
        split_groups["train"] & split_groups["validation"]
        or split_groups["train"] & split_groups["test"]
        or split_groups["validation"] & split_groups["test"]
    ):
        raise AssertionError("A part group appears in more than one split.")
    for split, indices in split_indices.items():
        if set(labels[indices]) != {0, 1}:
            raise ValueError(f"The {split} split must contain both classes.")
    return split_indices


def _select_test_samples(
    records: list[dict], test_indices: list[int], project_root: Path
) -> list[dict]:
    selected = []
    for label, label_name in ((0, "normal"), (1, "defect")):
        candidates = sorted(
            (records[index] for index in test_indices if records[index]["label"] == label),
            key=lambda record: record["image_path"],
        )
        if not candidates:
            raise ValueError(f"No {label_name} image is available in the test split.")
        record = candidates[0]
        sample_id = f"{label_name}-01"
        filename = f"{sample_id}.jpg"
        selected.append(
            {
                "id": sample_id,
                "display_name": "정상 시험 샘플" if label == 0 else "불량 시험 샘플",
                "expected_label": label,
                "file_name": filename,
                "source_image_path": record["image_path"],
                "group": record["group"],
            }
        )

    examples_dir = project_root / "examples"
    examples_dir.mkdir(parents=True, exist_ok=True)
    public_samples = []
    private_sources = []
    for sample in selected:
        source = project_root / Path(sample["source_image_path"])
        shutil.copyfile(source, examples_dir / sample["file_name"])
        public_samples.append(
            {
                "id": sample["id"],
                "display_name": sample["display_name"],
                "expected_label": sample["expected_label"],
                "file_name": sample["file_name"],
            }
        )
        private_sources.append(
            {
                "id": sample["id"],
                "image_path": sample["source_image_path"],
                "group": sample["group"],
                "expected_label": sample["expected_label"],
            }
        )
    _write_json(examples_dir / "test_samples.json", {"samples": public_samples})
    _write_csv(
        project_root / "reports" / "test_sample_sources.csv",
        ["id", "image_path", "group", "expected_label"],
        private_sources,
    )
    return selected


def _choose_validation_threshold(
    scores: np.ndarray, labels: np.ndarray
) -> tuple[float, dict]:
    unique_scores = np.unique(scores)
    midpoints = (unique_scores[:-1] + unique_scores[1:]) / 2
    candidates = np.unique(
        np.concatenate(
            (
                np.asarray([unique_scores[0] - 1.0, unique_scores[-1] + 1.0]),
                midpoints,
            )
        )
    )

    best_threshold = float(candidates[0])
    best_metrics = None
    best_key = None
    for threshold in candidates:
        predictions = (scores >= threshold).astype(np.int32)
        metrics = {
            "f1": float(f1_score(labels, predictions, zero_division=0)),
            "defect_precision": float(
                precision_score(labels, predictions, zero_division=0)
            ),
            "defect_recall": float(recall_score(labels, predictions, zero_division=0)),
        }
        key = (metrics["f1"], metrics["defect_recall"], float(threshold))
        if best_key is None or key > best_key:
            best_key = key
            best_threshold = float(threshold)
            best_metrics = metrics

    if best_metrics is None:
        raise ValueError("Validation threshold selection did not produce a result.")
    return best_threshold, best_metrics


def train_model(
    data_dir: Path = DEFAULT_DATA_DIR,
    project_root: Path = PROJECT_ROOT,
    seed: int = SEED,
) -> dict:
    records = build_dataset_index(data_dir, project_root)
    labels = np.asarray([record["label"] for record in records], dtype=np.int32)
    groups = np.asarray([record["group"] for record in records])

    labels_path = project_root / "labels.csv"
    _write_csv(
        labels_path,
        ["image_path", "mask_path", "label", "group"],
        records,
    )
    split_indices = split_by_group(records, seed)
    split_manifest = []
    for split, indices in split_indices.items():
        split_manifest.extend(
            {
                "image_path": records[index]["image_path"],
                "group": records[index]["group"],
                "label": records[index]["label"],
                "split": split,
            }
            for index in indices
        )
    split_manifest.sort(key=lambda row: row["image_path"])
    split_manifest_path = project_root / "artifacts" / "split_manifest.csv"
    _write_csv(
        split_manifest_path,
        ["image_path", "group", "label", "split"],
        split_manifest,
    )

    split_summary = {}
    for split, indices in split_indices.items():
        split_summary[split] = {
            "images": len(indices),
            "groups": len({groups[index] for index in indices}),
            "normal": int(np.sum(labels[indices] == 0)),
            "defect": int(np.sum(labels[indices] == 1)),
            "group_names": sorted({str(groups[index]) for index in indices}),
        }

    selected_samples = _select_test_samples(
        records, split_indices["test"], project_root
    )

    features = []
    for record in records:
        image_path = project_root / Path(record["image_path"])
        with Image.open(image_path) as image:
            features.append(extract_features(image))
    feature_matrix = np.asarray(features, dtype=np.float32)

    classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight="balanced",
            max_iter=3000,
            random_state=seed,
            solver="liblinear",
        ),
    )
    train_indices = split_indices["train"]
    validation_indices = split_indices["validation"]
    test_indices = split_indices["test"]
    classifier.fit(feature_matrix[train_indices], labels[train_indices])

    validation_scores = classifier.decision_function(
        feature_matrix[validation_indices]
    )
    threshold, validation_threshold_metrics = _choose_validation_threshold(
        validation_scores, labels[validation_indices]
    )
    test_scores = classifier.decision_function(feature_matrix[test_indices])
    test_predictions = (test_scores >= threshold).astype(np.int32)
    matrix = confusion_matrix(
        labels[test_indices], test_predictions, labels=[0, 1]
    ).tolist()
    true_negative, false_positive = matrix[0]
    false_negative, true_positive = matrix[1]

    misclassified = []
    for index, prediction, score in zip(
        test_indices, test_predictions, test_scores, strict=True
    ):
        actual = int(labels[index])
        predicted = int(prediction)
        if actual != predicted:
            misclassified.append(
                {
                    "image_path": records[index]["image_path"],
                    "group": records[index]["group"],
                    "true_label": actual,
                    "predicted_label": predicted,
                    "model_score": float(score),
                    "decision_threshold": threshold,
                    "error_type": (
                        "false_positive" if actual == 0 else "false_negative"
                    ),
                }
            )

    metadata = {
        "model_version": MODEL_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "seed": seed,
        "decision_threshold": threshold,
        "threshold_selection": {
            "split": "validation",
            "objective": "maximum F1; ties use higher defect recall, then higher threshold",
            "metrics_at_selected_threshold": validation_threshold_metrics,
            "images": len(validation_indices),
            "groups": split_summary["validation"]["groups"],
        },
        "dataset": {
            "images": len(records),
            "normal": int(np.sum(labels == 0)),
            "defect": int(np.sum(labels == 1)),
        },
        "splits": split_summary,
        "classifier": {
            "name": "LogisticRegression",
            "class_weight": "balanced",
            "solver": "liblinear",
            "max_iter": 3000,
            "scaler_fit_split": "train",
        },
    }
    evaluation = {
        "model_version": MODEL_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "decision_threshold": threshold,
        "threshold_selection": metadata["threshold_selection"],
        "dataset": metadata["dataset"],
        "seed": seed,
        "split_manifest": _relative_path(split_manifest_path, project_root),
        "splits": split_summary,
        "test": {
            "images": len(test_indices),
            "groups": split_summary["test"]["groups"],
            "normal": int(np.sum(labels[test_indices] == 0)),
            "defect": int(np.sum(labels[test_indices] == 1)),
            "accuracy": float(accuracy_score(labels[test_indices], test_predictions)),
            "defect_precision": float(
                precision_score(labels[test_indices], test_predictions, zero_division=0)
            ),
            "defect_recall": float(
                recall_score(labels[test_indices], test_predictions, zero_division=0)
            ),
            "confusion_matrix": {
                "labels": ["normal", "defect"],
                "rows_are": "true labels",
                "columns_are": "predicted labels",
                "matrix": matrix,
                "counts": {
                    "true_negative": true_negative,
                    "false_positive": false_positive,
                    "false_negative": false_negative,
                    "true_positive": true_positive,
                },
            },
            "misclassified_images": len(misclassified),
        },
        "model_score_note": (
            "LogisticRegression decision_function margin; not an accuracy value "
            "and not a calibrated real-world defect probability."
        ),
    }
    metadata["test_metrics"] = evaluation["test"]
    model_path = project_root / "models" / MODEL_PATH.name
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": classifier, "metadata": metadata}, model_path)
    _write_json(
        project_root / "models" / "preprocessing.json",
        preprocessing_spec(),
    )
    _write_json(project_root / "reports" / "evaluation.json", evaluation)
    _write_csv(
        project_root / "reports" / "misclassified_cases.csv",
        [
            "image_path",
            "group",
            "true_label",
            "predicted_label",
            "model_score",
            "decision_threshold",
            "error_type",
        ],
        misclassified,
    )
    report_lines = [
        "# Held-out test evaluation",
        "",
        f"- Model: `{MODEL_VERSION}`",
        f"- Preprocessing: `{PREPROCESSING_VERSION}`",
        f"- Test images / groups: {len(test_indices)} / {split_summary['test']['groups']}",
        f"- Threshold (chosen on validation only): `{threshold:.8f}`",
        f"- Accuracy: {evaluation['test']['accuracy']:.4f}",
        f"- Defect precision: {evaluation['test']['defect_precision']:.4f}",
        f"- Defect recall: {evaluation['test']['defect_recall']:.4f}",
        f"- Confusion matrix (true rows, predicted columns; normal, defect): `{matrix}`",
        f"- Misclassified test images: {len(misclassified)} "
        "(paths and errors in `misclassified_cases.csv`)",
        "",
        evaluation["model_score_note"],
        "This small dataset is an educational metal-surface baseline, not a product quality guarantee.",
    ]
    (project_root / "reports" / "evaluation.md").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )
    return {
        "metadata": metadata,
        "evaluation": evaluation,
        "misclassified": misclassified,
        "selected_samples": selected_samples,
        "model_path": model_path,
        "labels_path": labels_path,
        "split_manifest_path": split_manifest_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the CPU KolektorSDD image classifier."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    result = train_model(args.data_dir, args.project_root, args.seed)
    evaluation = result["evaluation"]
    test = evaluation["test"]
    print(f"Dataset: {evaluation['dataset']}")
    print(f"Model: {result['model_path']}")
    print(f"Split manifest: {result['split_manifest_path']}")
    print(f"Threshold (validation only): {evaluation['decision_threshold']:.8f}")
    print(
        "Test metrics (actual held-out predictions): "
        f"accuracy={test['accuracy']:.4f}, "
        f"defect_precision={test['defect_precision']:.4f}, "
        f"defect_recall={test['defect_recall']:.4f}"
    )
    print(f"Test confusion matrix [normal, defect]: {test['confusion_matrix']['matrix']}")
    print(f"Misclassified test images: {len(result['misclassified'])}")
    for case in result["misclassified"]:
        print(
            f"  {case['image_path']}: true={case['true_label']} "
            f"predicted={case['predicted_label']} score={case['model_score']:.6f} "
            f"({case['error_type']})"
        )
    print("Saved reports/evaluation.json and reports/misclassified_cases.csv")


if __name__ == "__main__":
    main()
