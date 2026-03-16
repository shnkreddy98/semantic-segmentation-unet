#!/bin/bash

# Downloads COCO train2017 images and annotations
# Expected structure after download:
#   data/train2017/        <- images
#   data/annotations/      <- json files

set -e

DATA_DIR="data"

mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

echo "Downloading train2017 images (~18GB)..."
wget -c http://images.cocodataset.org/zips/train2017.zip

echo "Downloading annotations (~241MB)..."
wget -c http://images.cocodataset.org/annotations/annotations_trainval2017.zip

echo "Extracting train2017 images..."
unzip -q train2017.zip
rm train2017.zip

echo "Extracting annotations..."
unzip -q annotations_trainval2017.zip
rm annotations_trainval2017.zip

echo "Done. Directory structure:"
ls -lh
