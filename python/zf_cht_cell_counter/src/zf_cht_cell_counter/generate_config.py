import os
import pandas as pd
from pathlib import Path
import argparse

def gen_simple_csv(img_dir, out_csv="zf_counter_config.csv"):
    """
    Generate a CSV listing all valid image files in img_dir.
    Each file is marked with run=False by default.
    """
    # collect files
    filepaths = []
    used_stems = set()
    for f in os.listdir(img_dir):
        if not os.path.isfile(os.path.join(img_dir, f)):
            continue
        # check extension
        if not f.lower().endswith((".png", ".tif", ".tiff", ".jpeg", ".jpg")):
            continue
        # skip masks
        if f.endswith("mask.png"):
            continue
        
        stem = Path(f).stem
        if stem not in used_stems:
            used_stems.add(stem)
            filepaths.append(f)

    df = pd.DataFrame({
        "file": sorted(filepaths),
        "run": False
    })

    # save to csv
    df.to_csv((Path(img_dir) / out_csv), index=False)
    print(f"CSV saved to {out_csv} with {len(df)} files.")

    return df

def main():
    parser = argparse.ArgumentParser(description="Generate a CSV of image files with default run=False")
    parser.add_argument("--img_dir", type=str, required=True, help="Directory containing image files")
    parser.add_argument("--out_csv", type=str, default="zf_counter_config.csv", help="Output CSV filename (default: zf_counter_config.csv)")
    args = parser.parse_args()
    gen_simple_csv(args.img_dir, args.out_csv)

if __name__ == "__main__":
    main()

  
