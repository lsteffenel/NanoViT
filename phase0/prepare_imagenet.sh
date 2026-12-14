#!/usr/bin/env bash
# Prepare ImageNet-1k (ILSVRC2012) au layout attendu par NanoViT :
#   data/imagenet/train/<wnid>/*.JPEG
#   data/imagenet/val/<wnid>/*.JPEG
#
# Prerequis : telecharger (compte https://image-net.org/download-images) et poser dans $ARCHIVES :
#   ILSVRC2012_img_train.tar      (~138 GB)
#   ILSVRC2012_img_val.tar        (~6.7 GB)
#   ILSVRC2012_devkit_t12.tar.gz  (ground truth val, ~24 MB)
#
# Usage :  ARCHIVES=./data/archives DATA_DIR=./data bash phase0/prepare_imagenet.sh
# Alternative si ImageNet existe deja ailleurs : ln -s /chemin/imagenet data/imagenet
set -euo pipefail
DATA_DIR=${DATA_DIR:-./data}
ARCHIVES=${ARCHIVES:-$DATA_DIR/archives}
OUT=$DATA_DIR/imagenet
TRAIN_TAR=$ARCHIVES/ILSVRC2012_img_train.tar
VAL_TAR=$ARCHIVES/ILSVRC2012_img_val.tar
DEVKIT=$ARCHIVES/ILSVRC2012_devkit_t12.tar.gz

for f in "$TRAIN_TAR" "$VAL_TAR" "$DEVKIT"; do
  [[ -f "$f" ]] || { echo "MANQUANT: $f"; exit 1; }
done
df -h "$DATA_DIR" | tail -1   # ~150 GB libres necessaires

mkdir -p "$OUT/train" "$OUT/val" "$OUT/_tmp"

echo "== train =="
tar -xf "$TRAIN_TAR" -C "$OUT/train"
for t in "$OUT"/train/*.tar; do
  wnid=$(basename "$t" .tar)
  mkdir -p "$OUT/train/$wnid"
  tar -xf "$t" -C "$OUT/train/$wnid"
  rm -f "$t"
done

echo "== val =="
tar -xf "$VAL_TAR" -C "$OUT/_tmp"
tar -xzf "$DEVKIT" -C "$OUT/_tmp"
GT=$(ls "$OUT"/_tmp/ILSVRC2012_devkit_t12/data/ILSVRC2012_validation_ground_truth.txt 2>/dev/null || ls "$OUT"/_tmp/data/ILSVRC2012_validation_ground_truth.txt)
while read -r img wnid; do
  mkdir -p "$OUT/val/$wnid"
  mv "$OUT/_tmp/$img" "$OUT/val/$wnid/" 2>/dev/null || true
done < "$GT"
rm -rf "$OUT/_tmp"

echo "train classes: $(ls "$OUT/train" | wc -l)  val classes: $(ls "$OUT/val" | wc -l)"
echo "OK -> $OUT"
