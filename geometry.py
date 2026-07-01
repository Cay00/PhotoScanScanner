import cv2
import numpy as np


def order_corners(points: np.ndarray) -> np.ndarray:
    pts = np.array(points, dtype=np.float32).reshape(4, 2)
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).reshape(-1)

    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(sums)]
    ordered[2] = pts[np.argmax(sums)]
    ordered[1] = pts[np.argmin(diffs)]
    ordered[3] = pts[np.argmax(diffs)]
    return ordered


def _normalize_crop_margin(crop_margin: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(crop_margin, tuple):
        return max(int(crop_margin[0]), 0), max(int(crop_margin[1]), 0)
    margin = max(int(crop_margin), 0)
    return margin, margin


def _source_padding(corners: np.ndarray, crop_margin: int) -> int:
    margin_x, margin_y = _normalize_crop_margin(crop_margin)
    if margin_x <= 0 and margin_y <= 0:
        return 0

    ordered = order_corners(corners)
    width, height = quad_output_size(ordered)
    _, (_, _), angle = cv2.minAreaRect(ordered)
    if width < height:
        angle += 90.0

    tilt = abs(angle) % 90.0
    if tilt > 45.0:
        tilt = 90.0 - tilt

    max_dim = max(width, height)
    rotation_extra = int(max_dim * np.sin(np.radians(tilt)) * 0.5)
    return max(margin_x, margin_y) + rotation_extra


def pad_image(image: np.ndarray, padding: int) -> np.ndarray:
    if padding <= 0:
        return image
    return cv2.copyMakeBorder(
        image,
        padding,
        padding,
        padding,
        padding,
        cv2.BORDER_CONSTANT,
        value=(255, 255, 255),
    )


def add_uniform_margin(image: np.ndarray, margin: int) -> np.ndarray:
    if margin <= 0:
        return image
    return pad_image(image, margin)


def quad_output_size(corners: np.ndarray) -> tuple[int, int]:
    width_top = np.linalg.norm(corners[1] - corners[0])
    width_bottom = np.linalg.norm(corners[2] - corners[3])
    height_left = np.linalg.norm(corners[3] - corners[0])
    height_right = np.linalg.norm(corners[2] - corners[1])
    width = int((width_top + width_bottom) / 2)
    height = int((height_left + height_right) / 2)
    return max(width, 1), max(height, 1)


def affine_rectify(
    image: np.ndarray,
    corners: np.ndarray,
    crop_margin: int | tuple[int, int] = 0,
) -> np.ndarray:
    ordered = order_corners(corners)
    center, (width, height), angle = cv2.minAreaRect(ordered)

    if width < height:
        width, height = height, width
        angle += 90.0

    margin_x, margin_y = _normalize_crop_margin(crop_margin)
    width = max(int(round(width + 2 * margin_x)), 1)
    height = max(int(round(height + 2 * margin_y)), 1)

    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    cosine = abs(matrix[0, 0])
    sine = abs(matrix[0, 1])
    bound_width = int(image.shape[1] * sine + image.shape[0] * cosine)
    bound_height = int(image.shape[1] * cosine + image.shape[0] * sine)

    matrix[0, 2] += bound_width / 2 - center[0]
    matrix[1, 2] += bound_height / 2 - center[1]

    rotated = cv2.warpAffine(
        image,
        matrix,
        (bound_width, bound_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    new_center = (bound_width / 2, bound_height / 2)
    return cv2.getRectSubPix(rotated, (width, height), new_center)


def rectify_photo(
    image: np.ndarray,
    corners: np.ndarray,
    margin: int = 0,
    crop_margin: int | tuple[int, int] = 0,
) -> np.ndarray:
    border = max(margin, 0)
    crop = _normalize_crop_margin(crop_margin)
    source_pad = _source_padding(corners, crop)
    padded = pad_image(image, source_pad)
    adjusted = corners + source_pad
    result = affine_rectify(padded, adjusted, crop_margin=crop)
    return add_uniform_margin(result, border)


def trim_white_border(
    image: np.ndarray,
    threshold: int = 240,
    margin: int = 12,
) -> np.ndarray:
    if image.ndim == 2:
        gray = image
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    content = gray < threshold
    if not np.any(content):
        return image

    ys, xs = np.where(content)
    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()

    height, width = image.shape[:2]
    y0 = max(0, y0 - margin)
    x0 = max(0, x0 - margin)
    y1 = min(height - 1, y1 + margin)
    x1 = min(width - 1, x1 + margin)

    cropped = image[y0 : y1 + 1, x0 : x1 + 1]
    return add_uniform_margin(cropped, margin)


def sort_quads_reading_order(quads: list[np.ndarray]) -> list[np.ndarray]:
    """Sortuje zdjęcia jak przy czytaniu: rząd po rzędzie (góra-dół), a w rzędzie od lewej do prawej."""
    if len(quads) <= 1:
        return quads

    centroids = np.array([quad.mean(axis=0) for quad in quads])
    row_threshold = max(50.0, (centroids[:, 1].max() - centroids[:, 1].min()) * 0.15)

    order_by_y = sorted(range(len(quads)), key=lambda index: centroids[index, 1])

    rows: list[list[int]] = [[order_by_y[0]]]
    for index in order_by_y[1:]:
        previous_index = rows[-1][-1]
        if centroids[index, 1] - centroids[previous_index, 1] <= row_threshold:
            rows[-1].append(index)
        else:
            rows.append([index])

    order: list[int] = []
    for row in rows:
        order.extend(sorted(row, key=lambda index: centroids[index, 0]))

    return [quads[index] for index in order]
