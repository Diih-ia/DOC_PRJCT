"""Combine image classification and GPS data into a QGIS-ready CSV."""

import argparse
import csv
import logging
import os
import sys

import cv2

from classify import classify_image
from extract_gps import extract_gps, list_image_files


logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")


def build_csv(folder, output_path, enable_ocr=True):
    """Classify each image and write its filename, GPS, and predicted class."""
    image_paths = list_image_files(folder)
    if not image_paths:
        raise ValueError(f"No supported image files found in {folder}")

    rows = []
    for index, image_path in enumerate(image_paths, start=1):
        try:
            predicted_class, _ = classify_image(image_path, enable_ocr=enable_ocr)
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            raise RuntimeError(f"Could not classify {image_path}: {error}") from error

        try:
            coordinates = extract_gps(image_path)
        except (OSError, ValueError, TypeError) as error:
            logging.warning("Could not read GPS from %s: %s", image_path, error)
            coordinates = None

        if coordinates is None:
            latitude, longitude = 0, 0
            gps_status = " (no GPS; using 0,0)"
        else:
            latitude, longitude = coordinates
            gps_status = ""

        rows.append(
            [os.path.basename(image_path), latitude, longitude, predicted_class]
        )
        print(
            f"[{index}/{len(image_paths)}] Processed "
            f"{os.path.basename(image_path)} -> {predicted_class}{gps_status}",
            flush=True,
        )

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["filename", "latitude", "longitude", "predicted_class"])
        writer.writerows(rows)

    return len(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Build a QGIS-ready CSV from a folder of photos."
    )
    parser.add_argument("folder", help="Folder containing the photos")
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="Skip EasyOCR and classify from color and shape only",
    )
    args = parser.parse_args()

    if not os.path.isdir(args.folder):
        print(f"Error: folder does not exist: {args.folder}", file=sys.stderr)
        return 1

    output_path = os.path.join("output", "signs.csv")
    try:
        image_count = build_csv(
            args.folder, output_path, enable_ocr=not args.no_ocr
        )
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(f"Processed {image_count} image(s). QGIS CSV: {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
