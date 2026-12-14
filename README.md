# DOC: road-sign mapping for Lens

This project uses simple OpenCV color and shape rules to classify road-sign
photos, reads GPS coordinates from photo EXIF data, and exports a CSV for QGIS.
It does not train a classifier. EasyOCR is used only to read text; EasyOCR uses
pre-trained OCR models internally, but this project does not train or directly
program those models.

## Project folders

```text
project/
├── classify.py
├── extract_gps.py
├── build_map_csv.py
├── evaluate.py
├── requirements.txt
├── data/
│   ├── raw/                 # field photos
│   └── test/
│       ├── stop/            # labeled evaluation photos
│       └── danger/
└── output/                  # generated CSV files and debug images
```

Put each test image in a folder named for its expected class. The examples
`stop` and `danger` above are examples of folder names, not a claim about which
signs are in your photos. Supported image extensions include JPG, PNG, TIFF,
and WebP.

## Installation

Create and activate a virtual environment:

```bash
python -m venv venv
```

On Linux or macOS:

```bash
source venv/bin/activate
```

On Windows:

```powershell
venv\Scripts\activate
```

Install the requirements:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

EasyOCR may download its French OCR model the first time OCR is used. It needs
an internet connection for that first download. The model is stored in
`output/easyocr/`, which is ignored by Git.

## Run the scripts

Classify one image and print the prediction with color, shape, and OCR reasoning:

```bash
python classify.py path/to/image.jpg
```

For a quick color-and-shape-only check that does not load OCR:

```bash
python classify.py path/to/image.jpg --no-ocr
```

Save intermediate images for a presentation:

```bash
python classify.py path/to/image.jpg --debug
```

The debug mask, detected contour, and enlarged OCR crop are saved in
`output/debug/`.

The classifier limits OpenCV and numerical libraries to one CPU thread,
reduces images larger than 1600 pixels on a side, and caps OCR crops at 1200
pixels on a side. OCR also uses a smaller processing canvas. These limits help
keep CPU and memory use manageable; they can be adjusted near the top of
`classify.py`.

Extract GPS coordinates for images directly inside a folder:

```bash
python extract_gps.py data/raw/
```

This writes `output/gps.csv` and prints progress after each photo. Photos
without usable GPS metadata remain in the CSV with latitude and longitude set
to `0,0`.

Classify the photos and combine their predictions with their GPS coordinates:

```bash
python build_map_csv.py data/raw/
```

For a quicker run without loading EasyOCR, classify using color and shape only:

```bash
python build_map_csv.py data/raw/ --no-ocr
```

This writes `output/signs.csv`. An image that cannot be read or classified is
reported as an error rather than silently receiving a prediction. Progress is
printed after each photo; photos without GPS are still included with `0,0`
coordinates and their predicted class.

Evaluate the classifier using labeled folders under `data/test/`:

```bash
python evaluate.py
```

An alternate test-folder path can be supplied:

```bash
python evaluate.py path/to/test
```

The reported accuracy for each class is the number of correct predictions
divided by the number of images in that class folder.

## Classification rules

The HSV ranges are at the top of `classify.py` in `HSV_RANGES`; adjust them to
match the lighting and colors of your photos. The program combines red, blue,
and yellow masks, chooses the largest sufficiently large colored contour, and
approximates its outline with `cv2.approxPolyDP`.

The rules are applied in this order:

1. OCR text containing `ZONE` and `30` predicts `zone_30`.
2. OCR text containing `STOP` predicts `stop`.
3. OCR text containing `30` or `50` inside a detected red circle predicts
   `limitation_30` or `limitation_50`.
4. Color and shape identify red triangles as `danger`, red circles as
   `interdiction`, blue circles as `obligation`, red octagons as `stop`, and
   yellow diamonds as `route_prioritaire`.
5. If none of these rules matches, the result is `autre`.

The output class names supplied for this project are `stop`, `limitation_30`,
`limitation_50`, `zone_30`, `danger`, `interdiction`, `obligation`,
`route_prioritaire`, `panneau_directionnel`, and `autre`. No detection rule
was supplied for `panneau_directionnel`, so the current script does not infer
that class. The blue-square rule describes an `indication` sign, but
`indication` is not in the supplied class list; those signs currently fall
back to `autre`. Add or change a class only after checking which sign types are
actually present in your photos and defining a rule for them.

These are visual heuristics, not a guarantee of correct recognition. Background
objects with the same colors can affect contour detection, so inspect the
debug images and tune the HSV ranges for your collection.

## Load the CSV in QGIS

1. Run `python build_map_csv.py data/raw/`.
2. In QGIS, choose **Layer > Add Layer > Add Delimited Text Layer**.
3. Select `output/signs.csv`.
4. Set **X field** to `longitude` and **Y field** to `latitude`.
5. Set the geometry CRS to **EPSG:4326** and add the layer.

Rows without GPS data use `0,0` coordinates, so they appear at the origin rather
than at their real location. Exclude those rows in QGIS if you do not want them
displayed.
