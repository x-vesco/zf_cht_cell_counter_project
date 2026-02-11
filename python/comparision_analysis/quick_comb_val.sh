#!/usr/bin/env bash
set -euo pipefail

IMAGE_DIR="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/comb_all_stch/crop_and_rotated/validation"
PATCH_DIR="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/comb_all_stch/patches/validation"
BASE_OUT="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/comb_all_stch/output"

for folder in "$BASE_OUT"/*; do
  [[ -d "$folder" ]] || continue
  name="$(basename "$folder")"

  json="$(find "$folder" -type f -name '*_hspc.json' | head -n 1)"
  [[ -n "$json" ]] || { echo "skip (no *_hspc.json): $folder"; continue; }

  python combine_instance_segs.py \
    --image_dir "$IMAGE_DIR" \
    --patch_dir "$PATCH_DIR" \
    --save_name "$name" \
    --json_path "$json" \
    --cht_final_dim "640,1286" \
    --cutoff 641
done
