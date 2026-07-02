# PhotoSplitter

A tool for automatically extracting individual photos from scanned images—for example, when multiple printed photos are placed on a single white scanner bed.

## How it works

1. **Detection** — analyzes the scan, detects content regions (non-white pixels), and identifies the bounding rectangles of individual photos, including slightly rotated ones.
2. **Preview & Adjustment** — before saving, an interactive editor opens, allowing you to fine-tune the detected photo boundaries.
3. **Extraction** — each photo is perspective-corrected, optionally cropped, and saved as a separate JPG file.

<img width="950" height="500" alt="image" src="https://github.com/user-attachments/assets/d1876344-67e3-4ffd-a200-1bdc26da0075" />

## Features

- Automatic detection of multiple photos in a single scan
- Rotation and perspective correction
- Interactive preview editor with support for moving, resizing, rotating, adjusting X/Y margins, and zooming
- Batch processing for a single file or an entire folder
- Optional white borders and automatic trimming of scanner background
- `--auto` mode to skip the editor when processing multiple scans

## Requirements

- Python 3.10+
- OpenCV
- NumPy (see `requirements.txt`)
- Tkinter (usually included with Python on Windows)

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
# default: process all images from assets/ → output/
python main.py

# process a single scan
python main.py path/to/scan.jpg

# process a folder without the editor
python main.py scans/ --auto

# with additional options
python main.py scans/ -o output/ --margin 20 --crop-margin 50 --trim
```

### Useful options
- `-o`, `--output` — output directory (default: `output/`)
- `--white-threshold` — scanner background brightness threshold (0–255, default: 235)
- `--min-area` — minimum photo area as a fraction of the scan (default: 0.015)
- `--margin` — white border around the output image (in pixels)
- `--crop-margin` — padding added around the detected photo before extraction
- `--trim` — lightly trim the white border after perspective correction
- `--auto` — skip the editor and save results immediately
- `--debug` — display detection steps and preview bounding boxes

Output files are named {scan_name}_01.jpg, {scan_name}_02.jpg, etc.

## Project structure

- `main.py` — entry point and CLI
- `detector.py` — photo detection
- `extractor.py` — extraction and saving
- `geometry.py` — perspective correction
- `review_editor.py` — interactive preview editor (Tkinter)
- `io_utils.py` — image loading and saving
