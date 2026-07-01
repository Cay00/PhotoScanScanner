from dataclasses import dataclass

import cv2
import numpy as np

from geometry import sort_quads_reading_order
from viewer import show_image


@dataclass
class DetectionConfig:
    white_threshold: int = 235
    min_area_ratio: float = 0.015
    max_area_ratio: float = 0.38
    max_detection_size: int = 2000
    morph_kernel_size: int = 9
    approx_epsilon_ratio: float = 0.02
    gap_ratio_threshold: float = 0.25
    debug: bool = False


def _downscale_for_detection(image: np.ndarray, max_size: int) -> tuple[np.ndarray, float]:
    height, width = image.shape[:2]
    longest = max(height, width)

    if longest <= max_size:
        return image, 1.0

    scale = max_size / longest
    resized = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return resized, scale


def _content_mask(image: np.ndarray, white_threshold: int) -> np.ndarray:
    background = np.all(image >= white_threshold, axis=2)
    return np.where(background, 0, 255).astype(np.uint8)


def _strengthen_mask(mask: np.ndarray, kernel_size: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)
    return opened


def _try_split_merged_contour(
    contour: np.ndarray,
    mask: np.ndarray,
    min_area: float,
) -> list[np.ndarray]:
    split_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    contour_mask = np.zeros_like(mask)
    cv2.drawContours(contour_mask, [contour], -1, 255, thickness=cv2.FILLED)

    eroded = cv2.erode(contour_mask, split_kernel, iterations=2)
    sub_contours, _ = cv2.findContours(eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = [c for c in sub_contours if cv2.contourArea(c) >= min_area]

    if len(valid) >= 2:
        return valid

    return [contour]


def _try_split_by_gap(
    contour: np.ndarray,
    content_mask: np.ndarray,
    min_area: float,
    gap_ratio_threshold: float,
    edge_margin_ratio: float = 0.15,
) -> list[np.ndarray]:
    x, y, width, height = cv2.boundingRect(contour)
    roi = content_mask[y : y + height, x : x + width].copy()
    contour_only = np.zeros((height, width), dtype=np.uint8)
    cv2.drawContours(contour_only, [contour - [x, y]], -1, 255, thickness=cv2.FILLED)
    roi[contour_only == 0] = 0

    best_split: list[np.ndarray] | None = None
    best_ratio = gap_ratio_threshold

    for axis in ("vertical", "horizontal"):
        if axis == "vertical":
            projection = np.sum(roi > 0, axis=0).astype(float)
            size = width
        else:
            projection = np.sum(roi > 0, axis=1).astype(float)
            size = height

        margin = int(size * edge_margin_ratio)
        if size - 2 * margin < 10:
            continue

        valley = margin + int(np.argmin(projection[margin : size - margin]))
        ratio = projection[valley] / max(projection.max(), 1.0)
        if ratio >= gap_ratio_threshold:
            continue

        left = roi.copy()
        right = roi.copy()
        if axis == "vertical":
            left[:, valley:] = 0
            right[:, :valley] = 0
        else:
            left[valley:, :] = 0
            right[:valley, :] = 0

        parts: list[np.ndarray] = []
        for part_mask in (left, right):
            sub_contours, _ = cv2.findContours(
                part_mask,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )
            if not sub_contours:
                break
            largest = max(sub_contours, key=cv2.contourArea)
            parts.append(largest + [x, y])

        if len(parts) == 2 and all(cv2.contourArea(part) >= min_area for part in parts):
            if ratio < best_ratio:
                best_ratio = ratio
                best_split = parts

    if best_split is not None:
        return best_split

    return [contour]


def _resolve_contour(
    contour: np.ndarray,
    content_mask: np.ndarray,
    strengthened_mask: np.ndarray,
    min_area: float,
    max_area: float,
    gap_ratio_threshold: float,
) -> list[np.ndarray]:
    area = cv2.contourArea(contour)
    if area < min_area:
        return []

    parts = [contour]
    if area > max_area:
        erosion_parts = _try_split_merged_contour(contour, strengthened_mask, min_area)
        if len(erosion_parts) >= 2:
            parts = erosion_parts

    resolved: list[np.ndarray] = []
    for part in parts:
        gap_parts = _try_split_by_gap(part, content_mask, min_area, gap_ratio_threshold)
        resolved.extend(gap_parts)

    return resolved


def _contour_to_quad(contour: np.ndarray, epsilon_ratio: float) -> np.ndarray | None:
    rect = cv2.minAreaRect(contour)
    quad = cv2.boxPoints(rect).astype(np.float32)

    hull = cv2.convexHull(contour)
    perimeter = cv2.arcLength(hull, True)
    epsilon = epsilon_ratio * perimeter
    approx = cv2.approxPolyDP(hull, epsilon, True)

    if len(approx) == 4:
        approx_quad = approx.reshape(4, 2).astype(np.float32)
        approx_area = cv2.contourArea(approx_quad)
        rect_area = rect[1][0] * rect[1][1]
        if rect_area > 0 and 0.85 <= approx_area / rect_area <= 1.15:
            return approx_quad

    return quad


def _scale_quad(quad: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1.0:
        return quad
    return (quad / scale).astype(np.float32)


def detect_photos(image: np.ndarray, config: DetectionConfig | None = None) -> list[np.ndarray]:
    config = config or DetectionConfig()
    working, scale = _downscale_for_detection(image, config.max_detection_size)

    mask = _content_mask(working, config.white_threshold)
    if config.debug:
        show_image("Maska: nie-białe piksele", mask, wait=False)

    strengthened = _strengthen_mask(mask, config.morph_kernel_size)
    if config.debug:
        show_image("Maska: morfologia", strengthened, wait=False)

    contours, _ = cv2.findContours(strengthened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    image_area = working.shape[0] * working.shape[1]
    min_area = image_area * config.min_area_ratio
    max_area = image_area * config.max_area_ratio

    candidate_contours: list[np.ndarray] = []
    for contour in contours:
        candidate_contours.extend(
            _resolve_contour(
                contour,
                mask,
                strengthened,
                min_area,
                max_area,
                config.gap_ratio_threshold,
            )
        )

    quads: list[np.ndarray] = []
    for contour in candidate_contours:
        if cv2.contourArea(contour) < min_area:
            continue

        quad = _contour_to_quad(contour, config.approx_epsilon_ratio)
        if quad is None:
            continue

        quads.append(_scale_quad(quad, scale))

    return sort_quads_reading_order(quads)
