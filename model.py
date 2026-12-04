from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageOps
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import balanced_accuracy_score, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

MODEL_VERSION = "1.1"
DEFAULT_DECISION_THRESHOLD = 0.2
DEFAULT_DATA_DIR = Path(__file__).parent / "data" / "KolektorSDD"
DEFAULT_MODEL_PATH = Path(__file__).parent / "models" / "defect_classifier.joblib"
IMAGE_SIZE = (160, 64)
CELL_SIZE = 8
ORIENTATION_BINS = 9


def extract_features(image: Image.Image) -> np.ndarray:
    """Create a compact HOG descriptor and grayscale histogram for one image."""
    grayscale = ImageOps.grayscale(image).resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
    pixels = np.asarray(grayscale, dtype=np.float32) / 255.0
    gradient_y, gradient_x = np.gradient(pixels)
    magnitude = np.hypot(gradient_x, gradient_y)
    orientation = np.mod(np.arctan2(gradient_y, gradient_x), np.pi)

    cell_rows = IMAGE_SIZE[1] // CELL_SIZE
    cell_columns = IMAGE_SIZE[0] // CELL_SIZE
    cell_histograms = np.zeros(
        (cell_rows, cell_columns, ORIENTATION_BINS), dtype=np.float32
    )
    bin_position = orientation * (ORIENTATION_BINS / np.pi)
    lower_bin = np.floor(bin_position).astype(np.int32) % ORIENTATION_BINS
    upper_weight = bin_position - np.floor(bin_position)
    lower_weight = 1.0 - upper_weight
    upper_bin = (lower_bin + 1) % ORIENTATION_BINS

    for row in range(cell_rows):
        for column in range(cell_columns):
            row_slice = slice(row * CELL_SIZE, (row + 1) * CELL_SIZE)
            column_slice = slice(column * CELL_SIZE, (column + 1) * CELL_SIZE)
            cell_bins = lower_bin[row_slice, column_slice].ravel()
            cell_magnitude = magnitude[row_slice, column_slice].ravel()
            cell_histograms[row, column] += np.bincount(
                cell_bins,
                weights=cell_magnitude * lower_weight[row_slice, column_slice].ravel(),
                minlength=ORIENTATION_BINS,
            )
            cell_histograms[row, column] += np.bincount(
                upper_bin[row_slice, column_slice].ravel(),
                weights=cell_magnitude * upper_weight[row_slice, column_slice].ravel(),
                minlength=ORIENTATION_BINS,
            )

    blocks = []
    for row in range(cell_rows - 1):
        for column in range(cell_columns - 1):
            block = cell_histograms[row : row + 2, column : column + 2].ravel()
            block /= np.sqrt(np.dot(block, block) + 1e-6)
            blocks.append(block)

    histogram, _ = np.histogram(pixels, bins=16, range=(0.0, 1.0), density=True)
    return np.concatenate((np.asarray(blocks).ravel(), histogram.astype(np.float32)))


def load_labeled_images(data_dir: Path = DEFAULT_DATA_DIR):
    """Read image/mask pairs; any non-zero mask pixel marks an image defective."""
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    records = []
    for mask_path in sorted(data_dir.glob("**/*_label.bmp")):
        image_path = mask_path.with_name(mask_path.name.removesuffix("_label.bmp") + ".jpg")
        if not image_path.is_file():
            raise FileNotFoundError(f"Image for label mask not found: {image_path}")
        with Image.open(mask_path) as mask:
            label = int(np.asarray(mask.convert("L")).max() > 0)
        records.append((image_path, label, mask_path.parent.name))

    if not records:
        raise ValueError(f"No '*_label.bmp' masks found in {data_dir}")
    labels = {record[1] for record in records}
    if labels != {0, 1}:
        raise ValueError("Training requires both normal and defective images.")
    return records


def _new_classifier():
    return make_pipeline(
        StandardScaler(),
        CalibratedClassifierCV(
            SVC(C=2.0, class_weight="balanced", kernel="rbf", random_state=42),
            method="sigmoid",
            cv=3,
            ensemble=False,
        ),
    )


def train_model(data_dir: Path = DEFAULT_DATA_DIR, model_path: Path = DEFAULT_MODEL_PATH):
    records = load_labeled_images(data_dir)
    features = []
    labels = []
    groups = []
    for image_path, label, group in records:
        with Image.open(image_path) as image:
            features.append(extract_features(image))
        labels.append(label)
        groups.append(group)

    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int32)
    group_array = np.asarray(groups)

    chosen_split = None
    best_score = float("inf")
    splitter = GroupShuffleSplit(n_splits=100, test_size=0.2, random_state=42)
    for train_indices, test_indices in splitter.split(x, y, group_array):
        if len(np.unique(y[train_indices])) < 2 or len(np.unique(y[test_indices])) < 2:
            continue
        rate_difference = abs(float(y[test_indices].mean()) - float(y.mean()))
        size_difference = abs(len(test_indices) / len(y) - 0.2)
        score = rate_difference + size_difference
        if score < best_score:
            best_score = score
            chosen_split = train_indices, test_indices

    if chosen_split is None:
        raise ValueError("Could not create a group-separated validation split with both classes.")

    train_indices, test_indices = chosen_split
    validation_model = _new_classifier()
    validation_model.fit(x[train_indices], y[train_indices])
    defect_index = int(np.flatnonzero(validation_model.classes_ == 1)[0])
    defect_probabilities = validation_model.predict_proba(x[test_indices])[:, defect_index]
    predictions = (defect_probabilities >= DEFAULT_DECISION_THRESHOLD).astype(np.int32)
    metrics = {
        "balanced_accuracy": float(balanced_accuracy_score(y[test_indices], predictions)),
        "defect_precision": float(precision_score(y[test_indices], predictions, zero_division=0)),
        "defect_recall": float(recall_score(y[test_indices], predictions, zero_division=0)),
        "decision_threshold": DEFAULT_DECISION_THRESHOLD,
        "validation_images": int(len(test_indices)),
        "validation_groups": int(len(np.unique(group_array[test_indices]))),
    }

    classifier = _new_classifier()
    classifier.fit(x, y)
    metadata = {
        "model_version": MODEL_VERSION,
        "decision_threshold": DEFAULT_DECISION_THRESHOLD,
        "image_count": int(len(y)),
        "normal_count": int(np.sum(y == 0)),
        "defect_count": int(np.sum(y == 1)),
        "validation": metrics,
        "image_size": IMAGE_SIZE,
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": classifier, "metadata": metadata}, model_path)
    return metadata


def predict_image(
    model_bundle, image: Image.Image, threshold: float = DEFAULT_DECISION_THRESHOLD
) -> tuple[int, float]:
    features = extract_features(image).reshape(1, -1)
    classifier = model_bundle["model"]
    probabilities = classifier.predict_proba(features)[0]
    defect_index = int(np.flatnonzero(classifier.classes_ == 1)[0])
    defect_probability = float(probabilities[defect_index])
    return int(defect_probability >= threshold), defect_probability
