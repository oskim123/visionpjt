from __future__ import annotations

from PIL import Image

from preprocessing import PREPROCESSING_VERSION, extract_features


def predict_image(model_bundle: dict, image: Image.Image) -> tuple[int, float]:
    metadata = model_bundle["metadata"]
    if metadata.get("preprocessing_version") != PREPROCESSING_VERSION:
        raise ValueError("Model and preprocessing versions do not match.")

    features = extract_features(image).reshape(1, -1)
    classifier = model_bundle["model"]
    score = float(classifier.decision_function(features)[0])
    threshold = float(metadata["decision_threshold"])
    return int(score >= threshold), score
