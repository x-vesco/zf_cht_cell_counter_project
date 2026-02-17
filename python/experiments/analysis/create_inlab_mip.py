import argparse
import re
import shutil
from pathlib import Path
from typing import Optional, Union
import numpy as np
from PIL import Image

def single_image_dir_stack(path: Union[str, Path],
                          basename: str,
                          output_dir: Union[str, Path],
                          simplify: bool = False):
    ## file path cleanup                        
    ex_dir = Path(path).expanduser().resolve()
    assert ex_dir.exists(), f"Directory {path.name} must exist"
    output_dir = Path(output_dir).expanduser().resolve()
    assert output_dir.exists(), f"Output Directory {output_dir.name} must exist"

    ## finding didgets for ex -- XY01 --> 01 to create save name
    rep_number = re.findall(r"\d+", str(path.name))[0] 
    if simplify:
        rep_number = int(rep_number)
        
    save_name = f"{basename}_{rep_number}.tif"
    out_path = output_dir / save_name
    img_files = sorted([f for f in ex_dir.iterdir() if f.suffix.lower() == ".tif"])
    list_arrs = []
    for file in img_files:
        img = Image.open(file)
        arr = np.array(img)
        if not list_arrs:
            list_arrs.append(arr)
        if np.shape(arr) == np.shape(list_arrs[0]):
            list_arrs.append(arr)
            
    if len(list_arrs) == 0:
        print(f"No images with consistent shape found in {ex_dir}, skipping.")
        return None
        
    stack = np.stack(list_arrs, axis=0)
    mip = stack.max(axis=0)         

    if mip.dtype != np.uint8:
        mip_norm = (mip - mip.min()) / (mip.max() - mip.min() + 1e-9)
        mip_8bit = (mip_norm * 255).astype(np.uint8)
    else:
        mip_8bit = mip
    
    img = Image.fromarray(mip_8bit, mode="RGB")
    img.save(out_path)
    print(f"Saved to {out_path}")
    return out_path
  
def dirwise_image_stack(iter_dir: Union[str, Path],
                        basename: str,
                        output_dir: Union[str, Path],
                        annotation_dir: Optional[Union[str, Path]] = None,
                        simplify: bool = False):
                          
     ## cleaning up paths                       
    iter_dir = Path(iter_dir).expanduser().resolve()
    assert iter_dir.exists(), f"Directory {iter_dir.name} must exist"
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    assert output_dir.exists(), f"Output Directory {output_dir.name} must exist"
    if annotation_dir:
        annotation_dir = Path(annotation_dir).expanduser().resolve()
        assert annotation_dir.exists(), f"Directory {annotation_dir.name} must exist"

    
    ## checking to see if matches XY01 and have .tif files
    xy_pattern = re.compile(r"^XY\d{2}$")
    img_dirs = sorted(
        f
        for f in iter_dir.iterdir()
        if f.is_dir()
           and xy_pattern.match(f.name)                  
           and any(child.suffix.lower() == ".tif"     
                   for child in f.iterdir())
    )
    
    if not img_dirs:
        print(f"No matching XY## subdirectories with .tif files found in {iter_dir}")
        return

    if img_dirs:
        for ind_dir in img_dirs:
            out_path = single_image_dir_stack(path = ind_dir,
                                              basename = basename,
                                              output_dir = output_dir,
                                              simplify = simplify)
            if out_path is not None and annotation_dir:
                base = out_path.stem
                seg_npy_path = annotation_dir / f"{base}_seg.npy"
                json_path = annotation_dir / f"{base}.json"
                new_seg_npy_path = output_dir / seg_npy_path.name
                new_json_path = output_dir / json_path.name
                if seg_npy_path.exists() and json_path.exists():
                    shutil.copy2(seg_npy_path, new_seg_npy_path)
                    shutil.copy2(json_path, new_json_path)
                    print(f"Copied _seg.npy and .json: {out_path.name}")
    return                              

def main():
    parser = argparse.ArgumentParser(
        description="Batch MIP creator for XY## subdirectories containing .tif stacks."
    )
    parser.add_argument(
        "--iter_dir",
        type=Path,
        help="Parent directory containing XY## subdirectories.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        help="Directory where output MIP .tif files will be saved.",
    )
    parser.add_argument(
        "--basename",
        type=str,
        help="Base name for output files will be {basename}_{dd}.tif.",
    )
    parser.add_argument(
        "--annotation_dir",
        type=str,
        help=f"Directory with _seg.npy or .json annotations (default = None)",
        default= None,
    )
    parser.add_argument(
        "--simplify",
        type=bool,
        help="Flag for converting XY01 to basename_1.tif no 01 (default = False)",
        default= None,
    )

    args = parser.parse_args()
    
    dirwise_image_stack(
        iter_dir=args.iter_dir,
        basename=args.basename,
        output_dir=args.output_dir,
        annotation_dir=args.annotation_dir,
        simplify=args.simplify
    )


if __name__ == "__main__":
    main()
                      
                            
