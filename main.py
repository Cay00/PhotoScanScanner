import argparse
from pathlib import Path

import cv2

from detector import DetectionConfig, detect_photos
from extractor import ExtractionConfig, PhotoRegion, extract_and_save
from io_utils import list_images, load_image
from review_editor import review_detected_regions
from viewer import draw_quads, show_image

DEFAULT_INPUT = Path("assets")
DEFAULT_EXTRACTION = ExtractionConfig()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rozbij skan ze zdjęciami na osobne pliki (obsługa obrotu i białych ramek).",
    )
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Plik skanu lub folder z obrazami (domyślnie: cały folder {DEFAULT_INPUT}/)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("output"),
        help="Folder wyjściowy (domyślnie: output/)",
    )
    parser.add_argument(
        "--white-threshold",
        type=int,
        default=235,
        help="Próg jasności tła skanera (0-255, domyślnie: 235)",
    )
    parser.add_argument(
        "--min-area",
        type=float,
        default=0.015,
        help="Minimalny udział powierzchni zdjęcia względem skanu (domyślnie: 0.015 = 1.5%%)",
    )
    parser.add_argument(
        "--margin",
        type=int,
        default=DEFAULT_EXTRACTION.margin,
        help=f"Biała obwódka wokół wyniku w pikselach (domyślnie: {DEFAULT_EXTRACTION.margin})",
    )
    parser.add_argument(
        "--crop-margin",
        type=int,
        default=DEFAULT_EXTRACTION.crop_margin,
        help=(
            f"Zapas od wykrytej krawędzi przed wycięciem w pikselach "
            f"(domyślnie: {DEFAULT_EXTRACTION.crop_margin})"
        ),
    )
    parser.add_argument(
        "--trim",
        action="store_true",
        help="Delikatnie przytnij białą obwódkę po prostowaniu (domyślnie: wyłączone)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Pokaż kroki detekcji i podgląd wykrytych ramek",
    )
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Pomin edytor podgladu i automatycznie przytnij wszystkie skany",
    )
    return parser.parse_args()


def process_scan(
    input_path: Path,
    output_dir: Path,
    detection_config: DetectionConfig,
    extraction_config: ExtractionConfig,
    debug: bool,
    review: bool,
) -> tuple[int, bool]:
    image = load_image(input_path)
    regions = [PhotoRegion(corners=quad) for quad in detect_photos(image, detection_config)]

    if not regions:
        print(f"  Brak wykrytych zdjęć: {input_path.name}")
        return 0, False

    auto_all_remaining = False
    if review:
        for region in regions:
            region.crop_margin_x = extraction_config.crop_margin
            region.crop_margin_y = extraction_config.crop_margin

        review_result = review_detected_regions(image, regions, input_path.name)
        if review_result.regions is None:
            print(f"  Pominieto skan po anulowaniu: {input_path.name}")
            return 0, False
        regions = review_result.regions
        auto_all_remaining = review_result.auto_all_remaining

    saved = extract_and_save(image, regions, output_dir, input_path.stem, extraction_config)
    print(f"  {input_path.name}: zapisano {len(saved)} zdjęć")

    if debug:
        preview = draw_quads(image, [region.corners for region in regions])
        show_image(f"Wykryte zdjęcia: {input_path.name}", preview)

    return len(saved), auto_all_remaining


def main():
    args = parse_args()

    detection_config = DetectionConfig(
        white_threshold=args.white_threshold,
        min_area_ratio=args.min_area,
        debug=args.debug,
    )
    extraction_config = ExtractionConfig(
        trim_border=args.trim,
        white_threshold=args.white_threshold,
        margin=args.margin,
        crop_margin=args.crop_margin,
    )

    images = list_images(args.input)
    args.output.mkdir(parents=True, exist_ok=True)

    total = 0
    review = not args.auto
    for image_path in images:
        saved, auto_all = process_scan(
            image_path,
            args.output,
            detection_config,
            extraction_config,
            args.debug,
            review,
        )
        total += saved
        if auto_all:
            review = False
            print("  Kolejne skany beda przycinane automatycznie.")

    if args.debug:
        cv2.destroyAllWindows()

    print(f"Gotowe. Łącznie zapisano {total} zdjęć do: {args.output}")


if __name__ == "__main__":
    main()
