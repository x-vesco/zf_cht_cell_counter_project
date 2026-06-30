import shutil
from pathlib import Path
from math import isnan
import pandas as pd
import os
import re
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
    "_weight.npy",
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
    "_mask.npy",
    "_weight.npy",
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

## well suipported by PIL
IMAGE_EXTS = (".png", ".tif", ".tiff", ".jpeg", ".jpg", ".nd2")
MODEL_INPUT_EXTS = IMAGE_EXTS + (".npy",)

EXT_PRIORITY = {
    ".nd2": 0,
    ".png": 1,
    ".tif": 2,
    ".tiff": 3,
    ".jpg": 4,
    ".jpeg": 5,
    ".npy": 6,
}

def _normalize_exclusion_root(name: str) -> str:
    raw = Path(str(name).strip()).name.lower()
    for ext in sorted(MODEL_INPUT_EXTS, key=len, reverse=True):
        if raw.endswith(ext):
            raw = raw[: -len(ext)]
            break
    stem = raw
    stem = re.sub(r"_(seg|mask|norm|probs|full|cellseg|overlap|flows)$", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"_p\d+$", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"^p\d+_", "", stem, flags=re.IGNORECASE)
    return stem

def _debug_model_input_collection() -> bool:
    return os.getenv("ZF_DEBUG_MODEL_INPUT_COLLECTION", "0").strip().lower() in {"1", "true", "yes", "y"}

def _debug_print_collection(message: str) -> None:
    if _debug_model_input_collection():
        print(f"[model_input_collection] {message}")

def _collect_model_input_paths(image_dir: str, exclude_rootnames: list[str] | None = None) -> list[str]:
    excluded_roots = {
        _normalize_exclusion_root(root_name)
        for root_name in (exclude_rootnames or [])
    }
    files = os.listdir(image_dir)
    base_to_ext = {}
    blocked_count = 0
    non_model_ext_count = 0
    excluded_count = 0
    overwritten_by_priority = 0
    blocked_examples = []
    excluded_examples = []

    for fname in files:
        if is_blocked_model_input_name(fname):
            blocked_count += 1
            if len(blocked_examples) < 8:
                blocked_examples.append(fname)
            continue
        base, ext = os.path.splitext(fname)
        ext = ext.lower()
        if ext not in MODEL_INPUT_EXTS:
            non_model_ext_count += 1
            continue
        normalized_base = _normalize_exclusion_root(base)
        if excluded_roots and normalized_base in excluded_roots:
            excluded_count += 1
            if len(excluded_examples) < 8:
                excluded_examples.append(f"{fname} -> {normalized_base}")
            continue
        if base in base_to_ext and EXT_PRIORITY[ext] < EXT_PRIORITY[base_to_ext[base]]:
            overwritten_by_priority += 1
            _debug_print_collection(
                f"Prefer {fname} over {base}{base_to_ext[base]} due to extension priority"
            )
        if (
            base not in base_to_ext
            or EXT_PRIORITY[ext] < EXT_PRIORITY[base_to_ext[base]]
        ):
            base_to_ext[base] = ext
    selected = sorted(
        os.path.join(image_dir, base + ext)
        for base, ext in base_to_ext.items()
    )

    _debug_print_collection(
        f"dir={image_dir} total_files={len(files)} selected={len(selected)} "
        f"blocked={blocked_count} non_model_ext={non_model_ext_count} "
        f"excluded={excluded_count} priority_swaps={overwritten_by_priority}"
    )
    if excluded_roots:
        _debug_print_collection(
            f"exclude_rootnames_normalized={sorted(excluded_roots)}"
        )
    if selected:
        preview = ', '.join(os.path.basename(p) for p in selected[:10])
        suffix = " ..." if len(selected) > 10 else ""
        _debug_print_collection(f"selected_preview={preview}{suffix}")
    if blocked_examples:
        _debug_print_collection(f"blocked_examples={blocked_examples}")
    if excluded_examples:
        _debug_print_collection(f"excluded_examples={excluded_examples}")
    if not selected:
        _debug_print_collection("No model inputs selected. Check exclude_rootnames and blocked suffix rules.")

    return selected
  
def resolve_model_input_path_from_base(base_path: str) -> str:
    """
    Given full path without extension, find best matching model input image.
    Skips masks/probs/seg/norm/derived files.
    """
    base = str(base_path)
    candidates = []

    for ext in MODEL_INPUT_EXTS:
        p = base + ext
        if os.path.exists(p) and not is_blocked_model_input_name(os.path.basename(p)):
            candidates.append(p)
    if not candidates:
        raise FileNotFoundError(
            f"No image found for base {base}. Tried: "
            + ", ".join(base + ext for ext in MODEL_INPUT_EXTS)
        )
    return sorted(
        candidates,
        key=lambda p: EXT_PRIORITY[Path(p).suffix.lower()]
    )[0]

## COPYING FUNCTIONS  
def _link_or_copy(src: str | os.PathLike, dst: str | os.PathLike) -> None:
    """Create dst by hardlinking src when possible; fallback to copy2."""
    src = Path(src).expanduser()
    dst = Path(dst).expanduser()
    if dst.exists() or dst.is_symlink():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        dst.hardlink_to(src)
    except OSError:
        shutil.copy2(src, dst)

def _copy_needed_sidecars(src_dir: Path, dst_dir: Path, basename: str, needed_exts=None) -> bool:
    """Copy/link required sidecar files for ``basename``.
    Returns ``False`` when one or more required sidecars are missing so callers can skip the corresponding base image.
    """
    if not needed_exts:
        return True
    sidecars = [src_dir / f"{basename}{suffix}" for suffix in needed_exts]
    if not all(sidecar.exists() for sidecar in sidecars):
        return False
    for sidecar in sidecars:
        _link_or_copy(sidecar, dst_dir / sidecar.name)
    return True

def copy_new_dir_filewise(tf_df: pd.DataFrame, new_dir, src_col="file_full", flag_col="useable", needed_exts=None):  
    dst = Path(new_dir).expanduser()
    dst.mkdir(parents=True, exist_ok=True)

    # Use your function to interpret truthiness
    sel = tf_df[flag_col].map(lambda v: comp_true_false(v) is True).fillna(False)

    for p in tf_df.loc[sel, src_col].dropna().astype(str):
        pth = Path(p).expanduser()
        if not pth.exists() or not pth.is_file():
            continue        
        if is_blocked_model_input_name(pth.name):
            continue
        ext = pth.suffix.lower()
        if ext not in IMAGE_EXTS and ext != ".npy":
            continue
        if not _copy_needed_sidecars(pth.parent, dst, pth.stem, needed_exts=needed_exts):
            continue
        _link_or_copy(pth, dst / pth.name)
        
def copy_new_dir(old_dir, new_dir, needed_exts = None, tf_dict = None):
    """
    Copy all model input files from old_dir to new_dir if they are different directories.
    """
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
        if ext not in MODEL_INPUT_EXTS:
            continue        
        basename = file_path.stem
        if not _copy_needed_sidecars(old_dir, new_dir, basename, needed_exts=needed_exts):
            continue
        _link_or_copy(file_path, new_dir / file_path.name)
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

