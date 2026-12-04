from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

PREPROCESSING_VERSION = "hog-brightness-v1"
IMAGE_SIZE = (160, 64)
CELL_SIZE = 8
ORIENTATION_BINS = 9
BRIGHTNESS_BINS = 16


def extract_features(image: Image.Image) -> np.ndarray:
    grayscale = ImageOps.grayscale(image).resize(
        IMAGE_SIZE, Image.Resampling.LANCZOS
    )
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
    upper_bin = (lower_bin + 1) % ORIENTATION_BINS
    upper_weight = bin_position - np.floor(bin_position)
    lower_weight = 1.0 - upper_weight

    for row in range(cell_rows):
        row_slice = slice(row * CELL_SIZE, (row + 1) * CELL_SIZE)
        for column in range(cell_columns):
            column_slice = slice(column * CELL_SIZE, (column + 1) * CELL_SIZE)
            magnitude_values = magnitude[row_slice, column_slice].ravel()
            lower_weights = lower_weight[row_slice, column_slice].ravel()
            upper_weights = upper_weight[row_slice, column_slice].ravel()
            cell_histograms[row, column] += np.bincount(
                lower_bin[row_slice, column_slice].ravel(),
                weights=magnitude_values * lower_weights,
                minlength=ORIENTATION_BINS,
            )
            cell_histograms[row, column] += np.bincount(
                upper_bin[row_slice, column_slice].ravel(),
                weights=magnitude_values * upper_weights,
                minlength=ORIENTATION_BINS,
            )

    normalized_blocks = []
    for row in range(cell_rows - 1):
        for column in range(cell_columns - 1):
            block = cell_histograms[row : row + 2, column : column + 2].ravel().copy()
            block /= np.sqrt(np.dot(block, block) + 1e-6)
            normalized_blocks.append(block)

    histogram, _ = np.histogram(
        pixels, bins=BRIGHTNESS_BINS, range=(0.0, 1.0), density=True
    )
    brightness_statistics = np.percentile(
        pixels, [0, 10, 25, 50, 75, 90, 100]
    ).astype(np.float32)
    brightness_statistics = np.concatenate(
        (
            np.asarray([pixels.mean(), pixels.std()], dtype=np.float32),
            brightness_statistics,
        )
    )

    return np.concatenate(
        (
            np.asarray(normalized_blocks, dtype=np.float32).ravel(),
            histogram.astype(np.float32),
            brightness_statistics,
        )
    )


def preprocessing_spec() -> dict:
    return {
        "version": PREPROCESSING_VERSION,
        "image": {
            "grayscale": "Pillow ImageOps.grayscale",
            "resize_width": IMAGE_SIZE[0],
            "resize_height": IMAGE_SIZE[1],
            "resampling": "LANCZOS",
            "pixel_range": [0.0, 1.0],
        },
        "hog": {
            "gradient": "numpy.gradient",
            "orientation_range_radians": "[0, pi)",
            "orientation_bins": ORIENTATION_BINS,
            "cell_size_pixels": CELL_SIZE,
            "block_cells": [2, 2],
            "normalization": "L2 with epsilon 1e-6",
            "magnitude_interpolation": "linear between adjacent orientation bins",
        },
        "brightness": {
            "histogram_bins": BRIGHTNESS_BINS,
            "histogram_range": [0.0, 1.0],
            "statistics": ["mean", "standard_deviation", "p0", "p10", "p25", "p50", "p75", "p90", "p100"],
        },
    }
