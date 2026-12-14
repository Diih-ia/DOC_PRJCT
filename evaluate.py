"""Measure rule-based classification accuracy on labeled test folders."""

import argparse
import os
import sys

import cv2

from classify import classify_image
from extract_gps import list_image_files


def evaluate(test_folder):
    """Print the accuracy for each class folder and return whether data existed."""
    if not os.path.isdir(test_folder):
        raise ValueError(f"Test folder does not exist: {test_folder}")

    class_folders = [
        name
        for name in sorted(os.listdir(test_folder))
        if os.path.isdir(os.path.join(test_folder, name))
    ]
    if not class_folders:
        raise ValueError(f"No class folders found in {test_folder}")

    found_images = False
    for class_name in class_folders:
        class_folder = os.path.join(test_folder, class_name)
        image_paths = list_image_files(class_folder)
        if not image_paths:
            print(f"{class_name}: no test images")
            continue

        found_images = True
        correct_count = 0
        for image_path in image_paths:
            try:
                predicted_class, _ = classify_image(image_path)
            except (OSError, ValueError, RuntimeError, cv2.error) as error:
                print(f"Warning: could not classify {image_path}: {error}")
                continue

            if predicted_class == class_name:
                correct_count += 1

        accuracy = correct_count / len(image_paths) * 100
        print(
            f"{class_name}: {correct_count}/{len(image_paths)} "
            f"correct ({accuracy:.1f}%)"
        )

    return found_images


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the classifier using data/test/<class_name>/ folders."
    )
    parser.add_argument(
        "test_folder",
        nargs="?",
        default=os.path.join("data", "test"),
        help="Folder of class-labeled images (default: data/test)",
    )
    args = parser.parse_args()

    try:
        found_images = evaluate(args.test_folder)
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    if not found_images:
        print("Error: no supported test images found.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
