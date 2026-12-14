"""Extract photo GPS coordinates and write them to a CSV file."""

import argparse
import csv
import logging
import os
import sys

from PIL import Image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".tif", ".tiff", ".png", ".webp"}

logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")


def list_image_files(folder):
    """Return image paths directly inside a folder, in a stable order."""
    return [
        os.path.join(folder, name)
        for name in sorted(os.listdir(folder))
        if os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS
        and os.path.isfile(os.path.join(folder, name))
    ]


def dms_to_decimal(degrees_minutes_seconds, reference):
    """Convert EXIF degrees/minutes/seconds and a compass direction to decimal."""
    if len(degrees_minutes_seconds) != 3:
        raise ValueError("GPS coordinate must contain degrees, minutes, seconds")

    degrees, minutes, seconds = (
        float(value) for value in degrees_minutes_seconds
    )
    decimal = degrees + minutes / 60 + seconds / 3600
    if reference in ("S", "W"):
        decimal = -decimal
    elif reference not in ("N", "E"):
        raise ValueError(f"Unknown GPS direction: {reference}")
    return decimal


def extract_gps(image_path):
    """Return (latitude, longitude), or None when usable GPS data is absent."""
    with Image.open(image_path) as image:
        exif = image.getexif()
        gps_info = exif.get_ifd(34853)

    latitude = gps_info.get(2)
    latitude_ref = gps_info.get(1)
    longitude = gps_info.get(4)
    longitude_ref = gps_info.get(3)

    if latitude is None or latitude_ref is None:
        return None
    if longitude is None or longitude_ref is None:
        return None

    if isinstance(latitude_ref, bytes):
        latitude_ref = latitude_ref.decode("ascii")
    if isinstance(longitude_ref, bytes):
        longitude_ref = longitude_ref.decode("ascii")

    return (
        dms_to_decimal(latitude, latitude_ref),
        dms_to_decimal(longitude, longitude_ref),
    )


def write_gps_csv(folder, output_path):
    """Write one row per image, using zero coordinates when GPS is unavailable."""
    image_paths = list_image_files(folder)
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["filename", "latitude", "longitude"])

        for index, image_path in enumerate(image_paths, start=1):
            has_gps = True
            try:
                coordinates = extract_gps(image_path)
            except (OSError, ValueError, TypeError) as error:
                logging.warning("Could not read GPS from %s: %s", image_path, error)
                coordinates = None

            if coordinates is None:
                latitude, longitude = 0, 0
                has_gps = False
            else:
                latitude, longitude = coordinates

            writer.writerow(
                [os.path.basename(image_path), latitude, longitude]
            )
            status = "" if has_gps else " (no GPS; using 0,0)"
            print(
                f"[{index}/{len(image_paths)}] Processed "
                f"{os.path.basename(image_path)}{status}",
                flush=True,
            )

    return len(image_paths)


def main():
    parser = argparse.ArgumentParser(
        description="Extract GPS coordinates from images in a folder."
    )
    parser.add_argument("folder", help="Folder containing the photos")
    args = parser.parse_args()

    if not os.path.isdir(args.folder):
        print(f"Error: folder does not exist: {args.folder}", file=sys.stderr)
        return 1

    output_path = os.path.join("output", "gps.csv")
    try:
        image_count = write_gps_csv(args.folder, output_path)
    except OSError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(f"Processed {image_count} image(s). GPS CSV: {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
