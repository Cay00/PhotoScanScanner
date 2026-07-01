from dataclasses import dataclass
from pathlib import Path

import numpy as np

from geometry import rectify_photo, trim_white_border
from io_utils import save_image


@dataclass
class ExtractionConfig:
    trim_border: bool = False
    white_threshold: int = 235
    trim_margin: int = 0
    margin: int = 0
    crop_margin: int = 100


def extract_photo(
    image: np.ndarray,
    corners: np.ndarray,
    config: ExtractionConfig | None = None,
) -> np.ndarray:
    config = config or ExtractionConfig()
    warped = rectify_photo(
        image,
        corners,
        margin=config.margin,
        crop_margin=config.crop_margin,
    )

    if config.trim_border:
        return trim_white_border(warped, config.white_threshold, config.trim_margin)

    return warped


def extract_and_save(
    image: np.ndarray,
    corners_list: list[np.ndarray],
    output_dir: Path,
    stem: str,
    config: ExtractionConfig | None = None,
) -> list[Path]:
    config = config or ExtractionConfig()
    output_dir.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []
    for index, corners in enumerate(corners_list, start=1):
        photo = extract_photo(image, corners, config)
        path = output_dir / f"{stem}_{index:02d}.jpg"
        save_image(path, photo)
        saved.append(path)

    return saved
