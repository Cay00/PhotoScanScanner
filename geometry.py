import cv2
import numpy as np


def order_corners(points: np.ndarray) -> np.ndarray:
    """Uporządkuj 4 punkty: lewy-góra, prawy-góra, prawy-dół, lewy-dół."""
    pts = np.array(points, dtype=np.float32).reshape(4, 2)
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).reshape(-1)

    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(sums)]
    ordered[2] = pts[np.argmax(sums)]
    ordered[1] = pts[np.argmin(diffs)]
    ordered[3] = pts[np.argmax(diffs)]
    return ordered


def expand_quad(corners: np.ndarray, margin: float) -> np.ndarray:
    """Powiększ czworokąt równomiernie od środka (bez przycinania do krawędzi obrazu)."""
    ordered = order_corners(corners)
    center = ordered.mean(axis=0)
    distances = np.linalg.norm(ordered - center, axis=1)
    avg_distance = distances.mean()

    if avg_distance < 1e-6:
        return ordered

    scale = (avg_distance + margin) / avg_distance
    return (center + (ordered - center) * scale).astype(np.float32)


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
    """Dodaj równy biały margines ze wszystkich stron wyniku."""
    if margin <= 0:
        return image
    return pad_image(image, margin)


def _corner_angles(ordered: np.ndarray) -> np.ndarray:
    angles = []
    for index in range(4):
        previous = ordered[index]
        current = ordered[(index + 1) % 4]
        nxt = ordered[(index + 2) % 4]
        vector_a = previous - current
        vector_b = nxt - current
        cosine = np.dot(vector_a, vector_b) / (np.linalg.norm(vector_a) * np.linalg.norm(vector_b))
        angles.append(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
    return np.array(angles)


def needs_perspective_correction(corners: np.ndarray, angle_tolerance: float = 12.0) -> bool:
    ordered = order_corners(corners)
    angles = _corner_angles(ordered)
    return np.any(np.abs(angles - 90.0) > angle_tolerance)


def quad_output_size(corners: np.ndarray) -> tuple[int, int]:
    width_top = np.linalg.norm(corners[1] - corners[0])
    width_bottom = np.linalg.norm(corners[2] - corners[3])
    height_left = np.linalg.norm(corners[3] - corners[0])
    height_right = np.linalg.norm(corners[2] - corners[1])
    width = int((width_top + width_bottom) / 2)
    height = int((height_left + height_right) / 2)
    return max(width, 1), max(height, 1)


def affine_rectify(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Prostuj zdjęcie przez rotację i wycięcie, bez obcinania przy krawędziach skanu."""
    ordered = order_corners(corners)
    center, (width, height), angle = cv2.minAreaRect(ordered)

    if width < height:
        width, height = height, width
        angle += 90.0

    width = max(int(width), 1)
    height = max(int(height), 1)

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


def perspective_warp(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    ordered = order_corners(corners)
    width, height = quad_output_size(ordered)

    destination = np.array(
        [[0, 0], [width, 0], [width, height], [0, height]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(ordered, destination)
    return cv2.warpPerspective(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )


def rectify_photo(image: np.ndarray, corners: np.ndarray, margin: int = 0) -> np.ndarray:
    """
    Wyprostuj zdjęcie z równym marginesem:
    - padding obrazu źródłowego (żeby rotacja nie obcinała krawędzi),
    - powiększenie czworokąta,
    - równy margines na wyniku.
    """
    pad = max(margin, 0)
    padded = pad_image(image, pad)
    adjusted = expand_quad(corners, margin) + pad

    if needs_perspective_correction(adjusted):
        result = perspective_warp(padded, adjusted)
    else:
        result = affine_rectify(padded, adjusted)

    return add_uniform_margin(result, margin)


def trim_white_border(
    image: np.ndarray,
    threshold: int = 240,
    margin: int = 12,
) -> np.ndarray:
    """Opcjonalne delikatne przycięcie białej obwódki wokół treści."""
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
    """Sortuj zdjęcia: góra→dół, w wierszu lewo→prawo."""
    if len(quads) <= 1:
        return quads

    centroids = np.array([quad.mean(axis=0) for quad in quads])
    median_y = np.median(centroids[:, 1])
    row_threshold = max(50.0, (centroids[:, 1].max() - centroids[:, 1].min()) * 0.15)

    def sort_key(index: int) -> tuple[float, float]:
        y, x = centroids[index]
        return (0 if y < median_y else 1, x)

    order = sorted(range(len(quads)), key=sort_key)
    return [quads[index] for index in order]
