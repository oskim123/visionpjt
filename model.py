"""Training, validation, evaluation, and prediction logic for the equipment app."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier


ID_COLUMN = "사례ID"
CATEGORY_COLUMN = "제품유형"
TARGET_COLUMN = "고장여부"
CATEGORY_VALUES = ("L", "M", "H")
NUMERIC_COLUMNS = (
    "대기온도_K",
    "공정온도_K",
    "회전속도_rpm",
    "토크_Nm",
    "공구사용시간_min",
)
FEATURE_COLUMNS = (CATEGORY_COLUMN, *NUMERIC_COLUMNS)


class DataValidationError(ValueError):
    """Raised when an input CSV does not match the app's data requirements."""


@dataclass
class TrainingResult:
    model: Pipeline
    metrics: dict[str, float]
    confusion: np.ndarray
    baseline_metrics: dict[str, float]
    baseline_confusion: np.ndarray
    train_rows: int
    test_rows: int
    train_class_counts: dict[int, int]
    test_class_counts: dict[int, int]
    feature_ranges: dict[str, tuple[float, float]]


def _require_columns(data: pd.DataFrame, required: tuple[str, ...]) -> None:
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise DataValidationError("필수 열이 없습니다: " + ", ".join(missing))


def _clean_features(data: pd.DataFrame) -> pd.DataFrame:
    _require_columns(data, FEATURE_COLUMNS)
    features = data.loc[:, FEATURE_COLUMNS].copy()

    for column in FEATURE_COLUMNS:
        blank = features[column].isna() | features[column].astype(str).str.strip().eq("")
        if blank.any():
            rows = (np.flatnonzero(blank.to_numpy()) + 2).tolist()
            raise DataValidationError(
                f"'{column}' 열에 빈 값이 있습니다. CSV 행 번호 예시: {rows[:5]}"
            )

    categories = features[CATEGORY_COLUMN].astype(str).str.strip()
    invalid_categories = sorted(set(categories) - set(CATEGORY_VALUES))
    if invalid_categories:
        raise DataValidationError(
            "'제품유형'은 L, M, H 중 하나여야 합니다. 잘못된 값: "
            + ", ".join(invalid_categories)
        )
    features[CATEGORY_COLUMN] = categories

    for column in NUMERIC_COLUMNS:
        converted = pd.to_numeric(features[column], errors="coerce")
        invalid = converted.isna() | ~np.isfinite(converted)
        if invalid.any():
            rows = (np.flatnonzero(invalid.to_numpy()) + 2).tolist()
            raise DataValidationError(
                f"'{column}' 열에 잘못된 숫자가 있습니다. CSV 행 번호 예시: {rows[:5]}"
            )
        features[column] = converted
    return features


def validate_training_data(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Validate training columns and return only the six features and binary labels."""
    _require_columns(data, (*FEATURE_COLUMNS, TARGET_COLUMN))
    features = _clean_features(data)

    labels = pd.to_numeric(data[TARGET_COLUMN], errors="coerce")
    invalid = labels.isna() | ~labels.isin((0, 1))
    if invalid.any():
        raise DataValidationError("'고장여부'는 비어 있지 않은 0 또는 1이어야 합니다.")
    labels = labels.astype(int)
    counts = labels.value_counts()
    if any(counts.get(label, 0) < 2 for label in (0, 1)):
        raise DataValidationError("층화 분할을 위해 정상·고장 사례가 각각 2건 이상 필요합니다.")
    return features, labels


def validate_prediction_data(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Validate an unlabeled prediction CSV and return features and display identifiers."""
    if TARGET_COLUMN in data.columns:
        raise DataValidationError(
            "예측 CSV에는 '고장여부' 정답 열을 넣지 마세요. 정답 없는 자료만 예측할 수 있습니다."
        )
    features = _clean_features(data)
    if ID_COLUMN in data.columns:
        identifiers = data[ID_COLUMN].astype("string").str.strip()
        blank = identifiers.isna() | identifiers.eq("")
        if blank.any():
            raise DataValidationError("'사례ID' 열에 빈 값이 있습니다.")
        identifiers = identifiers.reset_index(drop=True)
    else:
        identifiers = pd.Series(
            [f"행 {index}" for index in range(1, len(data) + 1)], name=ID_COLUMN
        )
    return features.reset_index(drop=True), identifiers


def _calculate_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "recall": float(recall_score(actual, predicted, pos_label=1, zero_division=0)),
        "precision": float(precision_score(actual, predicted, pos_label=1, zero_division=0)),
        "f1": float(f1_score(actual, predicted, pos_label=1, zero_division=0)),
    }


def train_model(data: pd.DataFrame) -> TrainingResult:
    """Fit preprocessing only on the training split, then evaluate on held-out data."""
    features, labels = validate_training_data(data)
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.2,
        stratify=labels,
        random_state=42,
    )
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "category",
                OneHotEncoder(categories=[list(CATEGORY_VALUES)], handle_unknown="ignore"),
                [CATEGORY_COLUMN],
            ),
            ("numeric", "passthrough", list(NUMERIC_COLUMNS)),
        ]
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                DecisionTreeClassifier(
                    max_depth=4,
                    min_samples_leaf=20,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    pipeline.fit(x_train, y_train)

    predicted = pipeline.predict(x_test)
    baseline_predicted = np.zeros(len(y_test), dtype=int)
    return TrainingResult(
        model=pipeline,
        metrics=_calculate_metrics(y_test.to_numpy(), predicted),
        confusion=confusion_matrix(y_test, predicted, labels=[0, 1]),
        baseline_metrics=_calculate_metrics(y_test.to_numpy(), baseline_predicted),
        baseline_confusion=confusion_matrix(y_test, baseline_predicted, labels=[0, 1]),
        train_rows=len(x_train),
        test_rows=len(x_test),
        train_class_counts={int(key): int(value) for key, value in y_train.value_counts().items()},
        test_class_counts={int(key): int(value) for key, value in y_test.value_counts().items()},
        feature_ranges={
            column: (float(x_train[column].min()), float(x_train[column].max()))
            for column in NUMERIC_COLUMNS
        },
    )


def predict_rows(model: Pipeline, data: pd.DataFrame, feature_ranges: dict) -> pd.DataFrame:
    """Classify unlabeled rows at a fixed 0.5 threshold and report range warnings."""
    features, identifiers = validate_prediction_data(data)
    classifier = model.named_steps["classifier"]
    failure_class_index = int(np.flatnonzero(classifier.classes_ == 1)[0])
    failure_scores = model.predict_proba(features)[:, failure_class_index]
    labels = (failure_scores >= 0.5).astype(int)

    range_warnings = []
    out_of_range = []
    for _, row in features.iterrows():
        fields = [
            column
            for column in NUMERIC_COLUMNS
            if row[column] < feature_ranges[column][0]
            or row[column] > feature_ranges[column][1]
        ]
        out_of_range.append(bool(fields))
        range_warnings.append(", ".join(fields))

    results = features.copy()
    results.insert(0, ID_COLUMN, identifiers.to_numpy())
    results["분류 결과"] = np.where(labels == 1, "고장으로 예측", "정상으로 예측")
    results["고장 클래스 모델 점수"] = failure_scores
    results["학습 범위 이탈"] = np.where(out_of_range, "예", "아니요")
    results["범위 이탈 항목"] = range_warnings
    return results
