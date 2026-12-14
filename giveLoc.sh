#!/usr/bin/env bash
# tag_gps.sh - write test GPS coordinates into all photos in a folder
# Usage: ./tag_gps.sh [folder] [lat] [lon]

DIR="${1:-.}"
LAT="${2:-48.8584}"
LON="${3:-2.2945}"

if ! command -v exiftool >/dev/null 2>&1; then
    echo "exiftool not found. Install it first (e.g. sudo apt install libimage-exiftool-perl)" >&2
    exit 1
fi


LAT_REF="N"; LON_REF="E"
if (( $(echo "$LAT < 0" | bc -l) )); then LAT_REF="S"; LAT="${LAT#-}"; fi
if (( $(echo "$LON < 0" | bc -l) )); then LON_REF="W"; LON="${LON#-}"; fi

exiftool -overwrite_original \
    -GPSLatitude="$LAT" -GPSLatitudeRef="$LAT_REF" \
    -GPSLongitude="$LON" -GPSLongitudeRef="$LON_REF" \
    -ext jpg -ext jpeg -ext png -ext heic -ext tiff \
    "$DIR"

echo "Done. Verify with: exiftool -GPSPosition \"$DIR\"/*"
