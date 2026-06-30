from dataclasses import dataclass

import cv2
import numpy as np

from geometry import sort_quads_reading_order
from viewer import show_image


@dataclass
class DetectionConfig:
    white_threshold: int = 235
    min_area_ratio: float = 0.02
    max_area_ratio: float = 0.38
    max_detection_size: int = 2000
    morph_kernel_size: int = 15
    approx_epsilon_ratio: float = 0.02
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
    image_area: float,
    min_area: float,
) -> list[np.ndarray]:
    """Spróbuj rozdzielić zlepione zdjęcia przez erozję mostków."""
    split_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    contour_mask = np.zeros_like(mask)
    cv2.drawContours(contour_mask, [contour], -1, 255, thickness=cv2.FILLED)

    eroded = cv2.erode(contour_mask, split_kernel, iterations=2)
    sub_contours, _ = cv2.findContours(eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = [c for c in sub_contours if cv2.contourArea(c) >= min_area]

    if len(valid) >= 2:
        return valid

    return [contour]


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
    """
    Wykryj zdjęcia na skanie. Zwraca listę czworokątów (4 punkty x,y w pikselach oryginału).
    """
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
        area = cv2.contourArea(contour)
        if area < min_area:
            continue

        if area > max_area:
            candidate_contours.extend(
                _try_split_merged_contour(contour, strengthened, image_area, min_area)
            )
        else:
            candidate_contours.append(contour)

    quads: list[np.ndarray] = []
    for contour in candidate_contours:
        if cv2.contourArea(contour) < min_area:
            continue

        quad = _contour_to_quad(contour, config.approx_epsilon_ratio)
        if quad is None:
            continue

        quads.append(_scale_quad(quad, scale))

    return sort_quads_reading_order(quads)
