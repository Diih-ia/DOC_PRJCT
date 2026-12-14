"""Classify one road sign with simple color, shape, and OCR rules."""

import argparse
import os
import re
import sys

# Keep CPU-heavy libraries from using every available core.
for thread_variable in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[thread_variable] = "1"

import cv2
import numpy as np

cv2.setNumThreads(1)


# Tune these HSV limits if the colors in your photos look different.
HSV_RANGES = {
    "red": [
        (np.array([0, 70, 50]), np.array([10, 255, 255])),
        (np.array([170, 70, 50]), np.array([180, 255, 255])),
    ],
    "blue": [
        (np.array([90, 60, 40]), np.array([135, 255, 255])),
    ],
    "yellow": [
        (np.array([15, 70, 70]), np.array([40, 255, 255])),
    ],
}

MIN_CONTOUR_AREA_RATIO = 0.005
OCR_UPSCALE_FACTOR = 2
MAX_IMAGE_SIDE = 1600
MAX_OCR_CROP_SIDE = 1200
OCR_CANVAS_SIZE = 1280
OCR_LANGUAGES = ["fr"]

_OCR_READER = None


def resize_for_processing(image):
    """Reduce very large images while keeping their proportions."""
    height, width = image.shape[:2]
    largest_side = max(height, width)
    if largest_side <= MAX_IMAGE_SIDE:
        return image

    scale = MAX_IMAGE_SIDE / largest_side
    new_size = (round(width * scale), round(height * scale))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


def make_color_mask(hsv_image, color):
    """Build one mask, combining both red ranges when needed."""
    mask = np.zeros(hsv_image.shape[:2], dtype=np.uint8)
    for lower, upper in HSV_RANGES[color]:
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv_image, lower, upper))
    return mask


def find_sign(image):
    """Return the largest colored contour, its color, and the combined mask."""
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    color_masks = {
        color: make_color_mask(hsv_image, color) for color in HSV_RANGES
    }

    combined_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    for mask in color_masks.values():
        combined_mask = cv2.bitwise_or(combined_mask, mask)

    contours, _ = cv2.findContours(
        combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    min_area = image.shape[0] * image.shape[1] * MIN_CONTOUR_AREA_RATIO
    candidates = [contour for contour in contours if cv2.contourArea(contour) >= min_area]

    if not candidates:
        return None, None, combined_mask

    contour = max(candidates, key=cv2.contourArea)
    filled_contour = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.drawContours(filled_contour, [contour], -1, 255, thickness=cv2.FILLED)

    # Count each color only inside the selected contour.
    color_counts = {
        color: cv2.countNonZero(cv2.bitwise_and(mask, filled_contour))
        for color, mask in color_masks.items()
    }
    detected_color = max(color_counts, key=color_counts.get)
    if color_counts[detected_color] == 0:
        detected_color = None

    return contour, detected_color, combined_mask


def identify_shape(contour):
    """Estimate a basic shape from the contour polygon."""
    perimeter = cv2.arcLength(contour, True)
    if perimeter == 0:
        return "unknown"

    polygon = cv2.approxPolyDP(contour, 0.01 * perimeter, True)
    corners = len(polygon)
    area = cv2.contourArea(contour)
    circularity = 4 * np.pi * area / (perimeter * perimeter)

    if corners == 3:
        return "triangle"
    if corners == 8:
        return "octagon"
    if corners >= 9 and circularity > 0.78:
        return "circle"
    if corners == 4:
        x, y, width, height = cv2.boundingRect(contour)
        box_area = width * height
        if box_area and area / box_area < 0.7:
            return "diamond"
        return "square"
    if circularity > 0.78:
        return "circle"
    return "unknown"


def crop_and_upscale(image, contour):
    """Crop around the detected sign and keep the OCR input within a limit."""
    x, y, width, height = cv2.boundingRect(contour)
    padding = int(max(width, height) * 0.05)
    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(image.shape[1], x + width + padding)
    y2 = min(image.shape[0], y + height + padding)
    crop = image[y1:y2, x1:x2]

    scale = min(
        OCR_UPSCALE_FACTOR,
        MAX_OCR_CROP_SIDE / max(crop.shape[:2]),
    )
    new_width = max(1, round(crop.shape[1] * scale))
    new_height = max(1, round(crop.shape[0] * scale))
    enlarged = cv2.resize(
        crop,
        (new_width, new_height),
        interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA,
    )
    return enlarged


def read_sign_text(crop):
    """Read text with EasyOCR using a small CPU workload."""
    global _OCR_READER
    if _OCR_READER is None:
        try:
            import easyocr
        except ImportError as error:
            raise RuntimeError(
                "EasyOCR is required for text recognition; install requirements.txt"
            ) from error
        print(
            "Loading the French OCR reader on CPU (first use may download its model)...",
            file=sys.stderr,
            flush=True,
        )
        _OCR_READER = easyocr.Reader(
            OCR_LANGUAGES,
            gpu=False,
            verbose=False,
            model_storage_directory=os.path.join("output", "easyocr"),
        )

    text_parts = _OCR_READER.readtext(
        crop,
        detail=0,
        paragraph=False,
        batch_size=1,
        workers=0,
        canvas_size=OCR_CANVAS_SIZE,
        mag_ratio=1.0,
    )
    return " ".join(text_parts).strip()


def choose_class(color, shape, ocr_text):
    """Apply text rules first, then the color-and-shape rules."""
    normalized_text = re.sub(r"\s+", " ", ocr_text.upper())

    if "ZONE" in normalized_text and "30" in normalized_text:
        return "zone_30"
    if "STOP" in normalized_text:
        return "stop"
    if color == "red" and shape == "circle":
        if re.search(r"\b30\b", normalized_text):
            return "limitation_30"
        if re.search(r"\b50\b", normalized_text):
            return "limitation_50"

    family_rules = {
        ("red", "triangle"): "danger",
        ("red", "circle"): "interdiction",
        ("blue", "circle"): "obligation",
        ("red", "octagon"): "stop",
        ("yellow", "diamond"): "route_prioritaire",
    }
    return family_rules.get((color, shape), "autre")


def classify_image(image_path, debug=False, enable_ocr=True):
    """Return the predicted class and a short explanation."""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")
    image = resize_for_processing(image)

    contour, color, mask = find_sign(image)
    shape = "not detected"
    ocr_text = ""
    ocr_crop = None

    if contour is not None:
        shape = identify_shape(contour)
        ocr_crop = crop_and_upscale(image, contour)
        if enable_ocr:
            ocr_text = read_sign_text(ocr_crop)

    predicted_class = choose_class(color, shape, ocr_text)

    if contour is None:
        reasoning = "No sign contour detected; OCR was not run."
    elif not enable_ocr:
        reasoning = (
            f"color={color or 'unknown'}, shape={shape}, "
            "OCR=disabled by --no-ocr"
        )
    else:
        reasoning = (
            f"color={color or 'unknown'}, shape={shape}, "
            f"OCR={ocr_text or 'no text detected'}"
        )
        if color == "blue" and shape == "square":
            reasoning += (
                "; this matches the indication family, which is not a class "
                "in the supplied class list"
            )

    if debug:
        debug_dir = os.path.join("output", "debug")
        os.makedirs(debug_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(image_path))[0]

        cv2.imwrite(os.path.join(debug_dir, f"{base_name}_mask.png"), mask)
        contour_image = image.copy()
        if contour is not None:
            cv2.drawContours(contour_image, [contour], -1, (0, 255, 0), 3)
        cv2.imwrite(
            os.path.join(debug_dir, f"{base_name}_contour.png"), contour_image
        )
        if ocr_crop is not None:
            cv2.imwrite(os.path.join(debug_dir, f"{base_name}_ocr.png"), ocr_crop)

    return predicted_class, reasoning


def main():
    parser = argparse.ArgumentParser(
        description="Classify a road sign in one image."
    )
    parser.add_argument("image", help="Path to the image to classify")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Save the color mask, contour, and OCR crop in output/debug/",
    )
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="Skip EasyOCR and classify from color and shape only",
    )
    args = parser.parse_args()

    try:
        predicted_class, reasoning = classify_image(
            args.image, args.debug, enable_ocr=not args.no_ocr
        )
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(f"Predicted class: {predicted_class}")
    print(f"Reasoning: {reasoning}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
