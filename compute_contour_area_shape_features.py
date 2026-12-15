#!/usr/bin/env python3
"""Compute CellProfiler-style AreaShape features from closed 2-D contours.
python compute_contour_area_shape_features.py ../sim/biological_features/sampled_aligned_cell_contours.npz

"""
from __future__ import annotations
import argparse
import csv
import math
from pathlib import Path
from typing import Iterable
import numpy as np

FEATURE_NAMES = [
    "AreaShape_Area", "AreaShape_BoundingBoxArea", "AreaShape_BoundingBoxMaximum_X",
    "AreaShape_BoundingBoxMaximum_Y", "AreaShape_BoundingBoxMinimum_X",
    "AreaShape_BoundingBoxMinimum_Y", "AreaShape_Center_X", "AreaShape_Center_Y",
    "AreaShape_Compactness", "AreaShape_Eccentricity", "AreaShape_EquivalentDiameter",
    "AreaShape_EulerNumber", "AreaShape_Extent", "AreaShape_FormFactor",
    "AreaShape_MajorAxisLength", "AreaShape_MaxFeretDiameter", "AreaShape_MaximumRadius",
    "AreaShape_MeanRadius", "AreaShape_MedianRadius", "AreaShape_MinFeretDiameter",
    "AreaShape_MinorAxisLength", "AreaShape_Orientation", "AreaShape_Perimeter",
    "AreaShape_Solidity",
]
ZERNIKE_NAMES = [f"AreaShape_Zernike_{n}_{r}" for n in range(10) for r in range(n % 2, n + 1, 2)]
FEATURE_NAMES.extend(ZERNIKE_NAMES)


def polygon_area(points):
    x, y = points[:, 1], points[:, 0]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def convex_hull(points):
    pts = sorted({(float(x), float(y)) for x, y in points})
    if len(pts) <= 1:
        return np.asarray(pts, dtype=float)
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1], dtype=float)


def feret_diameters(hull):
    if len(hull) < 2:
        return 0.0, 0.0
    d = hull[:, None, :] - hull[None, :, :]
    maximum = float(np.sqrt(np.max(np.sum(d * d, axis=-1))))
    minimum = np.inf
    for start, end in zip(hull, np.roll(hull, -1, axis=0)):
        edge = end - start
        length = np.linalg.norm(edge)
        if length == 0:
            continue
        normal = np.asarray([-edge[1], edge[0]]) / length
        minimum = min(minimum, float(np.ptp(hull @ normal)))
    return maximum, float(0 if not np.isfinite(minimum) else minimum)


def rasterize(points):
    y0, y1 = int(np.floor(points[:, 0].min())), int(np.ceil(points[:, 0].max()))
    x0, x1 = int(np.floor(points[:, 1].min())), int(np.ceil(points[:, 1].max()))
    yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
    test_y, test_x = yy.astype(float) + 0.5, xx.astype(float) + 0.5
    py, px = points[:, 0], points[:, 1]
    inside = np.zeros(test_y.shape, dtype=bool)
    previous = len(points) - 1
    for current in range(len(points)):
        crosses = (py[current] > test_y) != (py[previous] > test_y)
        x_intersection = (px[previous] - px[current]) * (test_y - py[current]) / (py[previous] - py[current] + 1e-30) + px[current]
        inside ^= crosses & (test_x < x_intersection)
        previous = current
    return inside, y0, x0


def euler_number(mask):
    return 1

def zernike(points, center_x, center_y, radius):
    if len(points) == 0 or radius <= 0:
        return [0.0] * len(ZERNIKE_NAMES)
    x = (points[:, 1] - center_x) / radius
    y = (points[:, 0] - center_y) / radius
    rho = np.sqrt(x * x + y * y)
    keep = rho <= 1.0
    rho, theta = rho[keep], np.arctan2(y[keep], x[keep])
    result = []
    for n in range(10):
        for m in range(n % 2, n + 1, 2):
            radial = np.zeros_like(rho)
            for q in range((n - m) // 2 + 1):
                coefficient = ((-1) ** q * math.factorial(n - q) /
                               (math.factorial(q) * math.factorial((n + m) // 2 - q) * math.factorial((n - m) // 2 - q)))
                radial += coefficient * rho ** (n - 2 * q)
            result.append(float(abs(np.mean(radial * np.exp(-1j * m * theta)))))
    return result

def compute_one(contour):
    points = np.asarray(contour, dtype=float).reshape(-1, 2)
    points = points[np.all(np.isfinite(points), axis=1)]
    if len(points) < 3:
        raise ValueError("A contour must contain at least three finite points")
    if np.allclose(points[0], points[-1]):
        points = points[:-1]
    area = polygon_area(points)
    perimeter = float(np.sum(np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)))
    pixel_x, pixel_y = points[:, 1], points[:, 0]
    center_x, center_y = float(np.mean(pixel_x)), float(np.mean(pixel_y))
    covariance = np.cov(np.vstack([pixel_x, pixel_y]), bias=True) if len(pixel_x) > 1 else np.zeros((2, 2))
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0)
    major, minor = 4 * np.sqrt(eigenvalues)
    orientation = float(np.degrees(np.arctan2(eigenvectors[1, order[0]], eigenvectors[0, order[0]]))) if len(pixel_x) > 1 else 0.0
    hull = convex_hull(points[:, ::-1])
    hull_points = hull[:, ::-1]
    hull_area = polygon_area(hull_points) if len(hull_points) >= 3 else 0.0
    max_feret, min_feret = feret_diameters(hull)
    radii = np.sqrt((points[:, 1] - center_x) ** 2 + (points[:, 0] - center_y) ** 2)
    bbox_area = (points[:, 1].max() - points[:, 1].min() + 1) * (points[:, 0].max() - points[:, 0].min() + 1)
    radius = float(radii.max()) if len(radii) else 0.0
    values = {
        "AreaShape_Area": area, "AreaShape_BoundingBoxArea": bbox_area,
        "AreaShape_BoundingBoxMaximum_X": float(points[:, 1].max()), "AreaShape_BoundingBoxMaximum_Y": float(points[:, 0].max()),
        "AreaShape_BoundingBoxMinimum_X": float(points[:, 1].min()), "AreaShape_BoundingBoxMinimum_Y": float(points[:, 0].min()),
        "AreaShape_Center_X": center_x, "AreaShape_Center_Y": center_y,
        "AreaShape_Compactness": perimeter ** 2 / area if area else 0.0,
        "AreaShape_Eccentricity": float(np.sqrt(max(0, 1 - (minor / major) ** 2))) if major else 0.0,
        "AreaShape_EquivalentDiameter": float(np.sqrt(4 * area / np.pi)), "AreaShape_EulerNumber": 1.0,
        "AreaShape_Extent": float(area / bbox_area) if bbox_area else 0.0, "AreaShape_FormFactor": 4 * np.pi * area / perimeter ** 2 if perimeter else 0.0,
        "AreaShape_MajorAxisLength": float(major), "AreaShape_MaxFeretDiameter": max_feret,
        "AreaShape_MaximumRadius": radius, "AreaShape_MeanRadius": float(np.mean(radii)), "AreaShape_MedianRadius": float(np.median(radii)),
        "AreaShape_MinFeretDiameter": min_feret, "AreaShape_MinorAxisLength": float(minor), "AreaShape_Orientation": orientation,
        "AreaShape_Perimeter": perimeter, "AreaShape_Solidity": area / hull_area if hull_area else 0.0,
    }
    values.update(dict(zip(ZERNIKE_NAMES, zernike(points, center_x, center_y, radius))))
    return values


def iter_contours(path: Path) -> Iterable[tuple[str, int, np.ndarray]]:
    archive = np.load(path, allow_pickle=True)
    for group in sorted(archive.files):
        contours = np.asarray(archive[group])
        if contours.ndim != 3 or contours.shape[-1] != 2:
            raise ValueError(f"{group} must have shape (n_contours, n_points, 2), got {contours.shape}")
        for index, contour in enumerate(contours):
            yield group, index, contour


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or args.input.with_name(args.input.stem + "_area_shape_features.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["group", "contour_index", *FEATURE_NAMES])
        writer.writeheader()
        for group, index, contour in iter_contours(args.input):
            writer.writerow({"group": group, "contour_index": index, **compute_one(contour)})
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
