import cv2
import numpy as np


def show_image(window_name: str, image, max_width=1200, max_height=900, wait=True):
    h, w = image.shape[:2]
    scale = min(max_width / w, max_height / h, 1.0)
    resized = cv2.resize(image, (int(w * scale), int(h * scale)))

    cv2.imshow(window_name, resized)

    if wait:
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def draw_quads(image: np.ndarray, quads: list[np.ndarray]) -> np.ndarray:
    debug = image.copy()

    for index, quad in enumerate(quads, start=1):
        points = quad.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(debug, [points], isClosed=True, color=(0, 255, 0), thickness=3)

        center = quad.mean(axis=0).astype(int)
        cv2.putText(
            debug,
            str(index),
            tuple(center),
            cv2.FONT_HERSHEY_SIMPLEX,
            2.0,
            (0, 0, 255),
            4,
            cv2.LINE_AA,
        )

    return debug
