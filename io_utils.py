from pathlib import Path

import cv2


def load_image(path: str | Path):
    image = cv2.imread(str(path))

    if image is None:
        raise ValueError(f"Nie można wczytać obrazu: {path}")

    return image


def save_image(path: str | Path, image, quality: int = 95) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    if not cv2.imwrite(str(path), image, params):
        raise ValueError(f"Nie można zapisać obrazu: {path}")


def list_images(path: str | Path) -> list[Path]:
    path = Path(path)

    if path.is_file():
        return [path]

    if not path.is_dir():
        raise ValueError(f"Ścieżka nie istnieje: {path}")

    extensions = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
    images = [p for p in sorted(path.iterdir()) if p.suffix.lower() in extensions]

    if not images:
        raise ValueError(f"Brak obrazów w folderze: {path}")

    return images
