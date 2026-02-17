import os
import pandas as pd
from pathlib import Path
import argparse

from pathlib import Path
import pandas as pd

def swap_columns(df, col1, col2):
    col_list = list(df.columns)
    x, y = col_list.index(col1), col_list.index(col2)
    col_list[y], col_list[x] = col_list[x], col_list[y]
    df = df[col_list] #re index with new order
    return df
  
def find_filename_column(df: pd.DataFrame, valid_exts=(".png", ".jpg", ".jpeg", ".tif", ".tiff")):
    # normalize extensions once
    valid = {e.lower() for e in valid_exts}

    counts = {}
    for col in df.columns:
        s = df[col].dropna()
        # count values whose suffix matches valid_exts (case-insensitive)
        n = sum(Path(str(x)).suffix.lower() in valid for x in s)
        counts[col] = n

    if not counts:
        return None, {}

    # pick the column with the highest count (ties -> first max)
    best_col = max(counts, key=counts.get)
    return best_col, counts

def convert_windows_linux_path(path:str) -> str:
    """
    convert Windows file paths such as:
      X:\this\path\file.png to ~/network/X/this/path.file.png
    and outputs Path object  
    """
    if ":" in path:
        before_col, after_col = path.split(":")
          ## replace paths with 
        after_col = after_col.lstrip("\\/")
        after_col = after_col.replace("\\", "/")
        return str(Path(f"~/network/{before_col}/{after_col}").expanduser())
    else:
          ## already returning expanded path
        return str(Path(path).expanduser())        

def read_image_index(index_path, path_col_name, target_dir):
    """
    reading in indices of images organized as data_index file with path column of 
    indices with names of images with boolean variables
    
    args:
      index_path (str): .xlsx or .csv file path with paths to indices of usable images
      path_col_name (str): column in index_path where paths are located
      target_dir (str): directory chosen to place all usable images
    """
    if str(index_path).startswith("~"):
        index_path = os.path.expanduser(str(index_path))
    if str(target_dir).startswith("~"):
        target_dir = str(Path(target_dir).expanduser())
        
    index_path = convert_windows_linux_path(index_path)
    if str(index_path).endswith(".xlsx"):
        index_df = pd.read_excel(index_path)
    elif str(index_path).endswith(".csv"):
        index_df = pd.read_csv(index_path)
    else:
        raise ValueError(f"index_path: {index_path} must be excel or csv file")
    
    file_paths = index_df[path_col_name]
    
    valid_exts = (".png", ".jpg", ".jpeg", ".tif", ".tiff")

      ## iterating through filepaths to find images
      ## list of pd.dfs of all image indices 
    hash_dfs = []  
    for fp in file_paths:
            ## no windows paths
        fp = convert_windows_linux_path(fp)
        
        if fp.lower().endswith(".xlsx"):
            hash_dfs.append(pd.read_excel(fp))
        elif fp.lower().endswith(".csv"):
            hash_dfs.append(pd.read_csv(fp))
        elif fp.lower().endswith(valid_exts):
            shutil.copy2(fp, f"{target_dir}/{os.path.basename(fp)}")
        else:
            print("Filepath {fp} in index is not a valid filetype")
            
    if hash_dfs:
        common_colnames = set(hash_dfs[0].columns.tolist())
        for i in range(1, len(hash_dfs)):
            common_colnames = common_colnames.intersection(set(hash_dfs[i].columns.tolist()))
    
        # subset each df just to common terms -- create into single df
        ordered_cols = [c for c in hash_dfs[0].columns if c in common_colnames]
        clean_hash_dfs = [df[list(ordered_cols)] for df in hash_dfs]
        comb_hash = pd.concat(clean_hash_dfs)
        comb_filename, count = find_filename_column(comb_hash)
        comb_hash["file_full"] = (
        comb_hash[comb_filename].astype(str).apply(convert_windows_linux_path))
        comb_hash["file"] = (comb_hash["file_full"].apply(
          lambda p: os.path.basename(p) if pd.notna(p) else pd.NA))
        comb_hash_new = swap_columns(comb_hash.copy(), "file", comb_filename)
        return comb_hash_new  
       
def gen_simple_csv(img_dir, 
                    out_csv="zf_counter_config.csv", 
                    default: bool = True):
    """
    Generate a CSV listing all valid image files in img_dir.
    Each file is marked with run=True/False by default.
    """
    img_dir = Path(img_dir).expanduser().resolve()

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
        if f.endswith("mask.png",):
            continue
        if f.endswith("_cellseg.png"):
            continue

        stem = Path(f).stem
        if stem not in used_stems:
            used_stems.add(stem)
            filepaths.append(f)

    df = pd.DataFrame({
        "file": sorted(filepaths),
        "useable": default
    })

    # save to csv
    df.to_csv((Path(img_dir) / out_csv), index=False)
    print(f"CSV saved to {out_csv} with {len(df)} files.")

    return df

def main():
    parser = argparse.ArgumentParser(description="Generate a CSV of image files with default run=False")
    parser.add_argument("--img_dir", type=str, required=True, help="Directory containing image files")
    parser.add_argument("--out_csv", type=str, default="zf_counter_config.csv", help="Output CSV filename (default: zf_counter_config.csv)")
    parser.add_argument("--default", type=bool, default="True", help="Default True/False for usable var")
    args = parser.parse_args()
    gen_simple_csv(args.img_dir, args.out_csv)

if __name__ == "__main__":
    main()

  
