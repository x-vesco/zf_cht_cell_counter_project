import shutil
from pathlib import Path
from math import isnan
import pandas as pd
from PIL import Image


from zf_cht_cell_counter.preproc.gen_labels import gen_all_labelme

COMMON_DERIVED_SUFFIXES = (
    "_mask.png",
    "_norm.npy",
    "_seg.npy",
    "_probs.npy",
    "_full.npy",
    "_full.png",
    "_cellseg.png",
    "_overlap.png",
    "_flows.tif",
    "_flows.tiff",
    "_flows.png",
)

BLOCKED_IMAGE_SUFFIXES = (
    "_flows.tif",
    "_flows.tiff",
    "_flows.png",
    "_cellseg.png",
    "_overlap.png",
    "_full.png",
    "_probs.npy",
    "_seg.npy",
    "_norm.npy",
    "_full.npy",
    "_mask.png",
)

def normalize_to_root_name(name: str) -> str:
    s = Path(str(name).strip()).name.lower()
    for suff in sorted(COMMON_DERIVED_SUFFIXES, key=len, reverse=True):
        if s.endswith(suff):
            return s[: -len(suff)]
    return Path(s).stem

def is_blocked_model_input_name(filename: str) -> bool:
    """True when a file should never be treated as a model input image."""
    return str(filename).lower().endswith(BLOCKED_IMAGE_SUFFIXES)
  
def comp_true_false(x):
    if x is None or (isinstance(x, float) and isnan(x)): return None
    if isinstance(x, bool): return x
    if isinstance(x, (int, float)): return x != 0
    s = str(x).strip().lower()
    if s in {'1','true','yes','y','t','on'}: return True
    if s in {'0','false','no','n','f','off'}: return False
    return None

def copy_new_dir_filewise(tf_df: pd.DataFrame, new_dir, src_col="file_full", flag_col="useable"):
    dst = Path(new_dir).expanduser()
    dst.mkdir(parents=True, exist_ok=True)

    # Use your function to interpret truthiness
    sel = tf_df[flag_col].map(lambda v: comp_true_false(v) is True).fillna(False)

    for p in tf_df.loc[sel, src_col].dropna().astype(str):
        pth = Path(p).expanduser()
        if is_blocked_model_input_name(pth.name):
            continue
        dst_pth = dst / pth.name
        if (
            pth.exists()
            and not dst_pth.exists()
            and pth.suffix.lower() in (".png", ".nd2")
        ):
            shutil.copy2(pth, dst_pth)
        elif pth.exists() and pth.suffix.lower() in (".tif", ".tiff", ".jpg", ".jpeg"): 
            with Image.open(pth) as im:
                if im.mode != "RGB":
                    im = im.convert("RGB")
                im.save((dst / f"{pth.stem}.png"), format="PNG", optimize=True)

def copy_new_dir(old_dir, new_dir, needed_exts = None, tf_dict = None):
    """
    Copy all files from old_dir to new_dir if they are different directories.
    """
    import shutil

    old_dir = Path(old_dir).expanduser().resolve()
    new_dir = Path(new_dir).expanduser().resolve()

    if old_dir == new_dir: ## make sure not same folder
        return new_dir

    new_dir.mkdir(parents=True, exist_ok=True)
    if tf_dict is not None:
        ## find roots
        selected_roots = {
            normalize_to_root_name(k)
            for k, v in tf_dict.items()
            if comp_true_false(v) is True and str(k).strip()
        }   
        
        iter_files = [
            p for p in old_dir.iterdir()
            if p.is_file() and normalize_to_root_name(p.name) in selected_roots          
        ]
    else:
        iter_files = [p for p in old_dir.iterdir() if p.is_file()]
        
    for file_path in iter_files:
        if not file_path.is_file():
            continue
        if is_blocked_model_input_name(file_path.name):
            continue          
        ext = file_path.suffix.lower()
        basename = file_path.stem
        dst_path = new_dir / file_path.name
        if (ext == ".png" or ext == ".nd2") and not dst_path.exists(): ## added nd2 here
            if needed_exts:
                if not all((old_dir / f"{basename}{n}").exists() for n in needed_exts):
                    continue
            shutil.copy2(file_path, dst_path)
            if needed_exts:
                for n in needed_exts:
                    shutil.copy2((old_dir / f"{basename}{n}"), (new_dir / f"{basename}{n}"))
        elif ext in (".tif", ".tiff", ".jpg", ".jpeg"):
            if needed_exts:
                if not all((old_dir / f"{basename}{n}").exists() for n in needed_exts):
                    continue
            try:
                with Image.open(file_path) as im:
                    im.save((new_dir / f"{basename}.png"), format="PNG", optimize=True)
                if needed_exts:
                    for n in needed_exts:
                        shutil.copy2((old_dir / f"{basename}{n}"), (new_dir / f"{basename}{n}"))
            except Exception as e:
                print(f"Failed to convert to png {file_path}: {e}")
    ## now generate _mask.png images from .json for CHT annotations
    gen_all_labelme(str(new_dir))    

def get_model_path(model_pth, model_root, hf_id: str, hf_repo: str):
    ## for loading models 
    from huggingface_hub import hf_hub_download

      ## default for 'none' arg in finetune_unet
    if model_pth is None:
        return None
    
    ## defaulting to our locally stored state dicts
    ## MAY CHANGE THIS LATER TO CACHE AT CERTAIN PLACE IN USER'S COMPUTER
    ## https://cellpose.readthedocs.io/en/latest/installation.html#:~:text=main%20github%20readme.-,Built%2Din%20model%20directory,cellpose/models/%20.
    root = Path(model_root).expanduser()
    cand = root / str(model_pth)
    if cand.exists():
        ph = cand
    else:
        ph = hf_hub_download(repo_id=f"{hf_id}/{hf_repo}", filename=str(model_pth))
    return ph

