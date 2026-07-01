from dataclasses import dataclass
from pathlib import Path

import numpy as np

from geometry import rectify_photo, trim_white_border
from io_utils import save_image


@dataclass
class PhotoRegion:
    corners: np.ndarray
    crop_margin_x: int | None = None
    crop_margin_y: int | None = None


@dataclass
class ExtractionConfig:
    trim_border: bool = False
    white_threshold: int = 235
    trim_margin: int = 0
    margin: int = 0
    crop_margin: int = 50


def extract_photo(
    image: np.ndarray,
    region: np.ndarray | PhotoRegion,
    config: ExtractionConfig | None = None,
) -> np.ndarray:
    config = config or ExtractionConfig()
    if isinstance(region, PhotoRegion):
        corners = region.corners
        crop_margin = (
            config.crop_margin if region.crop_margin_x is None else region.crop_margin_x,
            config.crop_margin if region.crop_margin_y is None else region.crop_margin_y,
        )
    else:
        corners = region
        crop_margin = config.crop_margin

    warped = rectify_photo(
        image,
        corners,
        margin=config.margin,
        crop_margin=crop_margin,
    )

    if config.trim_border:
        return trim_white_border(warped, config.white_threshold, config.trim_margin)

    return warped


def extract_and_save(
    image: np.ndarray,
    regions: list[np.ndarray | PhotoRegion],
    output_dir: Path,
    stem: str,
    config: ExtractionConfig | None = None,
) -> list[Path]:
    config = config or ExtractionConfig()
    output_dir.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []
    for index, region in enumerate(regions, start=1):
        photo = extract_photo(image, region, config)
        path = output_dir / f"{stem}_{index:02d}.jpg"
        save_image(path, photo)
        saved.append(path)

    return saved
