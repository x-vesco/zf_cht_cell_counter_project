import argparse
import inspect
import itertools
from contextlib import nullcontext
import json
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List
import tempfile
import numpy as np
import gc
import torch

import pandas as pd
from zf_cht_cell_counter.utils.file_io import MODEL_INPUT_EXTS, is_blocked_model_input_name
from zf_cht_cell_counter.preproc.datasets import _get_spatial_hw

DISABLE_TMP_DIR = True
NON_SWEEP_KEYS = {
    "dataset",
    "run_validation",
    "validation_patch_dir",
    "validation_image_dir",
    "validation_cellprob_threshold",
    "cht_final_dim",
    "model_dir",
    "all_img_split_dir",
    "full_img_split_dir",
    "geom_config",
    "model_variants",
    "patch_dir",
    "hspc_patch_dir",    
}

TRAIN_DEFAULTS = {
    "aug_type": "original",
    "rgb_to_grey": "stdgreyconv",
    "mask_type": "hspc",
    "train_aug_multiply": 5,
    "batch_size": 16,
    "learning_rate": 3e-4,
    "epochs": 20,
    "fract_cell_threshold": 0.7,
    "needs_interpol": True,
    "loss_function": "weighted_bce",
    "loss_cht_only": True,
    "loss_weightmap_use": True,
    "weighted_BCEWithLogitsLoss": False,
    "optimizer": "AdamW",
    "number_non_improve": 10,
    "starting_model": None,
    "nd2_chan": None,
    "nd2_rgb_index": "GR",
    "post_proc_rescale": None,
    "implementation": "Unet",
    "starting_model_hparams_only": False,    
    "output_mode": "png",
}

TRAIN_BOOL_KEYS = {
  "needs_interpol", 
  "loss_cht_only", 
  "loss_weightmap_use", 
  "weighted_BCEWithLogitsLoss",
  "starting_model_hparams_only"
}

RGB_TO_GREY_CHOICES = [
    "rgb",
    "none",
    "stdgreyconv",
    "learn_grey",
    "auto",
    "pick_red",
    "pick_green",
    "pick_blue",
]

def _as_list(v: Any) -> List[Any]:
    if isinstance(v, list):
        return v
    return [v]

def _is_scalar(v: Any) -> bool:
    return isinstance(v, (str, int, float, bool)) or v is None

def _to_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        low = v.strip().lower()
        if low in {"true", "1", "yes", "y"}:
            return True
        if low in {"false", "0", "no", "n"}:
            return False
    return bool(v)

def _infer_sweep_keys(exp: Dict[str, Any]) -> List[str]:
    sweep_keys: List[str] = []
    for k, v in exp.items():
        if k in NON_SWEEP_KEYS:
            continue
        if isinstance(v, list) and len(v) > 0 and all(_is_scalar(x) for x in v):
            sweep_keys.append(k)
    return sweep_keys

def _required(exp: Dict[str, Any], key: str) -> Any:
    if key not in exp:
        raise KeyError(f"Experiment is missing required key: {key!r}")
    return exp[key]

def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)

def _apply_geom_config_defaults(merged: Dict[str, Any], *, dry_run: bool) -> tuple[Dict[str, Any], Any]:
    geom_config = merged.get("geom_config")
    original_split_cutoff = None
    if geom_config is None:
        return merged, original_split_cutoff

    gpath = Path(geom_config).expanduser().resolve()
    if not gpath.exists():
        if dry_run:
            return merged, original_split_cutoff
        raise FileNotFoundError(f"geom_config does not exist: {gpath}")

    gdict = _load_json(gpath)
    original_split_cutoff = gdict.get("split_cutoff")
    for k in ("patch_height", "cht_final_dim", "aug_type", "rgb_to_grey", "stitch_cutoff"):
        if k not in gdict:
            continue
        current_v = merged.get(k)
        if current_v is None:
            merged[k] = gdict[k]
            continue
        # Backward-compatible override: if the config still has legacy scalar
        # cht_final_dim but geom_config provides (height, width), prefer tuple dims.
        if (
            k == "cht_final_dim"
            and isinstance(current_v, (int, float))
            and isinstance(gdict[k], list)
            and len(gdict[k]) == 2
        ):
            merged[k] = gdict[k]
    return merged, original_split_cutoff
  
def _iter_combos(exp: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
    sweep_keys = _infer_sweep_keys(exp)
    grid = {k: _as_list(exp.get(k)) for k in sweep_keys}
    if not grid:
        yield {}
        return

    keys = list(grid.keys())
    values = [grid[k] for k in keys]
    for combo_vals in itertools.product(*values):
        yield dict(zip(keys, combo_vals))

def _normalize_stem(path_like: str) -> str:
    n = Path(path_like).name
    for suf in ("_mask.png", "_seg.npy", "_weight.npy"):
        if n.endswith(suf):
            return n[: -len(suf)]
    return Path(n).stem

def _iter_model_variants(exp: Dict[str, Any], combo: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
    merged = dict(exp)
    merged.update(combo)
    variants = merged.get("model_variants")
    if not variants:
        yield {
            "variant_name": "default",
            "starting_model": merged.get("starting_model"),
            "starting_model_hparams_only": variant.get("starting_model_hparams_only", merged.get("starting_model_hparams_only", TRAIN_DEFAULTS["starting_model_hparams_only"])),
            "exclude_rootnames": merged.get("exclude_rootnames", []),
            "mask_type": merged.get("mask_type", TRAIN_DEFAULTS["mask_type"]),
        }
        return
    if not isinstance(variants, list):
        raise TypeError("model_variants must be a list of objects.")
    for idx, variant in enumerate(variants):
        if not isinstance(variant, dict):
            raise TypeError("Each model_variants entry must be an object.")
        yield {
            "variant_name": str(variant.get("name", f"variant_{idx:02d}")),
            "starting_model": variant.get("starting_model", merged.get("starting_model")),
            "starting_model_hparams_only": variant.get("starting_model_hparams_only", merged.get("starting_model_hparams_only", TRAIN_DEFAULTS["starting_model_hparams_only"])),            
            "exclude_rootnames": variant.get("exclude_rootnames", []),
            "mask_type": variant.get("mask_type", merged.get("mask_type", TRAIN_DEFAULTS["mask_type"])),
        }

def _default_train_kwargs(exp: Dict[str, Any], 
                          combo: Dict[str, Any], 
                          *, 
                          create_dirs: bool, 
                          run_tag:str,
                          ) -> Dict[str, Any]:
    from zf_cht_cell_counter.deployed_loops.train import train_unet
    
    merged = dict(exp)
    merged.update(combo)
    
    root_dir = Path(_required(exp, "root_dir")).expanduser().resolve()
    mask_type = str(merged.get("mask_type", TRAIN_DEFAULTS["mask_type"])).lower()
    if mask_type == "hspc":
        explicit_patch_dir = merged.get("patch_dir", merged.get("hspc_patch_dir"))
        if explicit_patch_dir is not None:
            root_dir = Path(explicit_patch_dir).expanduser().resolve()
        else:
            has_split_dirs = all((root_dir / split).is_dir() for split in ("train", "test"))
            auto_patch_dir = root_dir / "patches"
            if (not has_split_dirs) and auto_patch_dir.is_dir():
                root_dir = auto_patch_dir

    model_root = Path(_required(exp, "model_dir")).expanduser().resolve()
    output_root = Path(merged.get("output_dir", model_root)).expanduser().resolve()
    model_path = model_root / run_tag
    output_path = output_root / run_tag
    
    kwargs: Dict[str, Any] = {
        "root_dir": root_dir,
        "model_path": model_path,
        "output_path": output_path,
    }
    
    train_param_names = set(inspect.signature(train_unet).parameters.keys())
    ignored = {"root_dir", "model_path", "output_path"}
    for k in (train_param_names - ignored):
        v = merged.get(k, TRAIN_DEFAULTS.get(k))
        if k in TRAIN_BOOL_KEYS:
            v = _to_bool(v)
        if k in {"train_aug_multiply", "batch_size", "epochs", "number_non_improve"} and v is not None:
            v = int(v)
        if k in {"learning_rate", "fract_cell_threshold"} and v is not None:
            v = float(v)
        kwargs[k] = v

    if create_dirs:
        kwargs["model_path"].mkdir(parents=True, exist_ok=True)
        kwargs["output_path"].mkdir(parents=True, exist_ok=True)

    return kwargs

def _resolve_model_meta_path(model_ref: Path) -> Path:
    if model_ref.suffix.lower() == ".json":
        return model_ref
    return Path(model_ref.with_suffix("").as_posix().removesuffix("_ckpt") + ".json")

def _read_run_json(model_ref: Path) -> Dict[str, Any]:
    return _load_json(_resolve_model_meta_path(model_ref))

def _coerce_starting_model_weight_path(starting_model: Any) -> Any:
    if starting_model in (None, ""):
        return None
    mpath = Path(str(starting_model)).expanduser().resolve()
    if mpath.suffix.lower() == ".json":
        return None
    return str(mpath)

def _build_train_arg_overrides(
    *,
    mask_type: str,
    exp: Dict[str, Any],
) -> Dict[str, Any]:
    overrides: Dict[str, Any] = {}
    hspc_rgb_to_grey_override = exp.get("hspc_rgb_to_grey_override")
    cht_rgb_to_grey_override = exp.get("cht_rgb_to_grey_override")

    if hspc_rgb_to_grey_override is not None and hspc_rgb_to_grey_override not in RGB_TO_GREY_CHOICES:
        raise ValueError(f"Invalid hspc_rgb_to_grey_override: {hspc_rgb_to_grey_override!r}. Must be one of {RGB_TO_GREY_CHOICES}.")
    if cht_rgb_to_grey_override is not None and cht_rgb_to_grey_override not in RGB_TO_GREY_CHOICES:
        raise ValueError(f"Invalid cht_rgb_to_grey_override: {cht_rgb_to_grey_override!r}. Must be one of {RGB_TO_GREY_CHOICES}.")

    if mask_type == "hspc" and hspc_rgb_to_grey_override is not None:
        overrides["rgb_to_grey"] = hspc_rgb_to_grey_override
    if mask_type == "tail" and cht_rgb_to_grey_override is not None:
        overrides["rgb_to_grey"] = cht_rgb_to_grey_override
        overrides["tail_rgb_to_grey"] = cht_rgb_to_grey_override
    return overrides

def _read_starting_model_defaults(starting_model: Any) -> Dict[str, Any]:
    if starting_model in (None, ""):
        return {}
    mpath = Path(str(starting_model)).expanduser().resolve()      
    meta_path = _resolve_model_meta_path(mpath)
    if not meta_path.exists():
        return {}
    run_meta = _read_run_json(mpath)
    load_keys = set(TRAIN_DEFAULTS.keys()) | {"mask_type"}
    return {k: v for k, v in run_meta.items() if k in load_keys and v is not None}

def _run_validation_workspace(
    *,
    exp: Dict[str, Any],
    run_tag: str,
    best_model: Path,
    run_meta: Dict[str, Any],
    train_kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Runs HSPC validation inference + stitching in isolated:
      <output_path>/<run_tag>/validation/{patches,crop_and_rotated,metrics}
    """
    from zf_cht_cell_counter.deployed_loops.run import run_unet
    from zf_cht_cell_counter.postproc.assemble import assemble_probs_per_dir
    
    if train_kwargs["mask_type"] != "hspc":
        return {"validation_ap_metrics_csv": None}

    do_validation = bool(exp.get("run_validation", False))
    if not do_validation:
        return {"validation_ap_metrics_csv": None}

    src_validation_patch_dir = Path(exp.get("validation_patch_dir", train_kwargs["root_dir"] / "validation"))
    src_validation_image_dir = exp.get("validation_image_dir")
    if src_validation_image_dir is None:
        raise KeyError(
            "validation_image_dir is required when run_validation=true "
            "(expected full CHT validation images like crop_and_rotated/validation)."
        )
    src_validation_image_dir = Path(src_validation_image_dir).expanduser().resolve()

    src_validation_patch_dir = src_validation_patch_dir.expanduser().resolve()
    if not src_validation_patch_dir.is_dir():
        raise FileNotFoundError(f"Missing validation patch dir: {src_validation_patch_dir}")
    if not src_validation_image_dir.is_dir():
        raise FileNotFoundError(f"Missing validation image dir: {src_validation_image_dir}")

    validation_root = train_kwargs["output_path"] / "validation"
    validation_stitched = validation_root / "stitched"
    validation_patch_dir = validation_root / "patches"
    validation_output_dir = validation_root / "metrics"

    shutil.copytree(src_validation_patch_dir, validation_patch_dir, dirs_exist_ok=True)
    validation_output_dir.mkdir(parents=True, exist_ok=True)

    merged_exp, _ = _apply_geom_config_defaults(dict(exp), dry_run=False)

    use_cell_med = merged_exp.get("med_cell_area", run_meta.get("med_cell_area", 10))
    use_cell_p95 = merged_exp.get("ninety_five_perc_area", run_meta.get("ninety_five_perc_area", 15))
    hspc_threshold = float(merged_exp.get("validation_cellprob_threshold", run_meta.get("best_threshold", 0.5)))
    cht_final_dim = merged_exp.get("cht_final_dim")
    if cht_final_dim is None:
        raise KeyError("cht_final_dim is required when run_validation=true (for assemble_probs_per_dir).")

    if isinstance(cht_final_dim, list):
        if len(cht_final_dim) != 2:
            raise ValueError(f"cht_final_dim list must have length 2, got {cht_final_dim!r}")
        cht_final_dim = tuple(int(v) for v in cht_final_dim)
    elif isinstance(cht_final_dim, tuple):
        if len(cht_final_dim) != 2:
            raise ValueError(f"cht_final_dim tuple must have length 2, got {cht_final_dim!r}")
        cht_final_dim = tuple(int(v) for v in cht_final_dim)
    else:
        cht_final_dim = int(cht_final_dim)

    run_unet(
        model_path=best_model,
        root_dir=validation_patch_dir,
        output_path=validation_output_dir,
        aug_type=train_kwargs["aug_type"],
        rgb_to_grey=train_kwargs["rgb_to_grey"],
        batch_size=train_kwargs["batch_size"],
        med_cell_area=use_cell_med,
        ninety_five_perc_area=use_cell_p95,
        fract_cell_threshold=train_kwargs["fract_cell_threshold"],
        mask_type="hspc",
        implementation=train_kwargs["implementation"],
        save_prob_maps=True,
        cellprob_threshold=hspc_threshold,
        post_proc_rescale=train_kwargs["post_proc_rescale"],
        nd2_chan=train_kwargs["nd2_chan"],
        nd2_rgb_index=train_kwargs["nd2_rgb_index"],        
    )

    validation_met_path = assemble_probs_per_dir(
        image_dir=str(src_validation_image_dir),
        patch_dir=str(validation_patch_dir),
        cht_final_dim=cht_final_dim,
        target_dir=str(validation_stitched),
        validation=True,
        cellprob_thresholds=[hspc_threshold],
        med_cell_area=use_cell_med,
        rgb_to_grey=train_kwargs["rgb_to_grey"],
        aug_type=train_kwargs["aug_type"],
        ninety_five_perc_area=use_cell_p95,
        cutoff=merged_exp.get("stitch_cutoff"),
        )
    return {"validation_ap_metrics_csv": str(validation_met_path)}

def _run_tail_combo(
    *,
    exp: Dict[str, Any],
    combo: Dict[str, Any],
    run_tag: str,
    dry_run: bool,
) -> Dict[str, Any]:
    merged = dict(exp)
    merged.update(combo)
    exclude_stems = {_normalize_stem(p) for p in _as_list(merged.get("exclude_rootnames", []))}    
    split_cutoff = None
    original_split_cutoff = None
    
    merged, original_split_cutoff = _apply_geom_config_defaults(merged, dry_run=dry_run)

    root_dir = Path(_required(exp, "root_dir")).expanduser().resolve()
    model_root = Path(_required(exp, "model_dir")).expanduser().resolve() / run_tag
    output_root = Path(merged.get("output_dir", exp["model_dir"])).expanduser().resolve() / run_tag

    chosen_split_cutoff = merged.get("split_cutoff", merged.get("cutoff", 2048))
    perc_test = float(merged.get("perc_test", 0.1))
    perc_val = float(merged.get("perc_val", 0.1))
    batch_size = int(merged.get("batch_size", 4))
    learning_rate = float(merged.get("learning_rate", 1e-4))
    finetune_lr = float(merged.get("finetune_learning_rate", learning_rate))
    non_improve = int(merged.get("number_non_improve", 10))
    ft_non_improve = int(merged.get("ft_number_non_improve", max(1, non_improve // 2)))
    ft_batch_size = int(merged.get("ft_batch_size", max(1, batch_size // 2)))
    run_large_finetune = _to_bool(merged.get("run_large_finetune", True))
    all_split_root = Path(merged.get("all_img_split_dir", root_dir / "all_img_split")).expanduser().resolve()
    full_split_root = Path(merged.get("full_img_split_dir", root_dir / "full_img_split")).expanduser().resolve()
    large_split_root = Path(merged.get("large_img_split_dir", root_dir / "large_img_split")).expanduser().resolve()    
    existing_split_roots = [p for p in (full_split_root, all_split_root) if p.is_dir()]
    src_split_root = existing_split_roots[0] if existing_split_roots else all_split_root
    split_cutoff = chosen_split_cutoff
    
    if dry_run:
        return {
            "best_model_path": None,
            "best_test_loss": None,
            "best_score": None,
            "best_threshold": None,
            "root_dir": str(src_split_root),
            "tail_split_cutoff": split_cutoff,
            "tail_full_learning_rate": learning_rate,
            "tail_finetune_learning_rate": finetune_lr,
        }

    from zf_cht_cell_counter.deployed_loops.run import test_unet
    from zf_cht_cell_counter.deployed_loops.train import train_unet
    def _stem(fp: Path) -> str:
        n = fp.name
        for suf in ("_mask.png", "_seg.npy", "_weight.npy"):
            if n.endswith(suf):
                return n[: -len(suf)]
        return fp.stem

    def _find_image(stem: str, split_dir: Path) -> Path | None:
        for ext in MODEL_INPUT_EXTS:
            p = split_dir / f"{stem}{ext}"
            if p.exists() and not is_blocked_model_input_name(p.name):
                return p
        return None
      
    def _collect_files(stem: str, split_dir: Path) -> list[Path]:
        out: list[Path] = []
        for fp in split_dir.iterdir():
            if not fp.is_file():
                continue
            if _stem(fp) != stem:
                continue
            if is_blocked_model_input_name(fp.name) and not fp.name.endswith(("_mask.png", "_seg.npy", "_weight.npy")):
                continue
            out.append(fp)
        return out

    if not existing_split_roots:
        raise FileNotFoundError(
            f"Missing split directories. Checked full_img_split={full_split_root} and all_img_split={all_split_root}"
        )
        
    use_temp_split = not (
        chosen_split_cutoff is None
        or (original_split_cutoff is not None and original_split_cutoff == chosen_split_cutoff)
    )
    if DISABLE_TMP_DIR:
        use_temp_split = False
    temp_ctx = tempfile.TemporaryDirectory(prefix=f"tail_split_{run_tag}_") if use_temp_split else nullcontext(None)
    with temp_ctx as tmp_dir:
        split_ctx = nullcontext(None)
        large_ctx = nullcontext(None)      
        if use_temp_split:
            tmp_root = Path(tmp_dir)
            full_split_dir = tmp_root / "full_img_split"
            large_split_dir = tmp_root / "large_img_split"
            has_large = False
            cutoff_int = int(chosen_split_cutoff)
            
            for split_name in ("train", "test", "validation"):
                src = src_split_root / split_name
                if not src.is_dir():
                    continue
                full_dest = full_split_dir / split_name
                large_dest = large_split_dir / split_name
                full_dest.mkdir(parents=True, exist_ok=True)
                large_dest.mkdir(parents=True, exist_ok=True)
                seen_stems: set[str] = set()
                
                for split_root in existing_split_roots:
                    src = split_root / split_name
                    if not src.is_dir():
                        continue
                    stems = sorted({
                        _stem(p) for p in src.iterdir()
                        if p.is_file() and not is_blocked_model_input_name(p.name)
                    })
                    for stem in stems:
                        if stem in seen_stems:
                            continue
                        if stem in exclude_stems:
                            continue                          
                        img_p = _find_image(stem, src)
                        if img_p is None:
                            continue
                        h, w = _get_spatial_hw(img_p)
                        is_large = w > cutoff_int or h > cutoff_int
                        dst = large_dest if is_large else full_dest
                        if is_large:
                            has_large = True
                        for fp in _collect_files(stem, src):
                            shutil.copy2(fp, dst / fp.name)
                        seen_stems.add(stem)
                        
            has_large = bool(has_large and run_large_finetune)
        else:
            full_split_dir = src_split_root
            large_split_dir = large_split_root if large_split_root.is_dir() else None
            has_large = bool(large_split_dir is not None and run_large_finetune)
            split_ctx = nullcontext(None)
            large_ctx = nullcontext(None)

        with split_ctx, large_ctx:
            common_train_kwargs = {
                "aug_type": merged.get("aug_type", "original"),
                "rgb_to_grey": merged.get("tail_rgb_to_grey", merged.get("rgb_to_grey", "stdgreyconv")),                "train_aug_multiply": int(merged.get("train_aug_multiply", 3)),
                "epochs": int(merged.get("epochs", 500)),
                "fract_cell_threshold": float(merged.get("fract_cell_threshold", 0.7)),
                "needs_interpol": _to_bool(merged.get("needs_interpol", False)),
                "mask_type": "tail",
                "implementation": merged.get("implementation", "Unet"),
                "weighted_BCEWithLogitsLoss": _to_bool(merged.get("weighted_BCEWithLogitsLoss", True)),
                "loss_function": merged.get("loss_function", TRAIN_DEFAULTS["loss_function"]),
                "loss_cht_only": _to_bool(merged.get("loss_cht_only", TRAIN_DEFAULTS["loss_cht_only"])),
                "loss_weightmap_use": _to_bool(merged.get("loss_weightmap_use", TRAIN_DEFAULTS["loss_weightmap_use"])),
                "optimizer": merged.get("optimizer", TRAIN_DEFAULTS["optimizer"]),
                "nd2_chan": merged.get("nd2_chan", None),
                "nd2_rgb_index": merged.get("nd2_rgb_index", None),
                "exclude_rootnames": _as_list(merged.get("exclude_rootnames", [])),                
            }
            if _to_bool(merged.get("starting_model_hparams_only", False)):
                merged["starting_model"] = None            

            full_model_dir = model_root / "full_img_split"
            full_output_dir = output_root / "full_img_split"
            full_model_dir.mkdir(parents=True, exist_ok=True)
            full_output_dir.mkdir(parents=True, exist_ok=True)
            full_model = train_unet(
                root_dir=str(full_split_dir),
                model_path=str(full_model_dir),
                output_path=str(full_output_dir),
                batch_size=batch_size,
                learning_rate=learning_rate,
                number_non_improve=non_improve,
                starting_model=_coerce_starting_model_weight_path(merged.get("starting_model", None)),
                **common_train_kwargs,
            )
            
            best_t = test_unet(
                model_path=full_model,
                root_dir=str(full_split_dir),
                output_path=str(full_output_dir),
                aug_type=common_train_kwargs["aug_type"],
                rgb_to_grey=common_train_kwargs["rgb_to_grey"],
                batch_size=batch_size,
                mask_type="tail",
                implementation=common_train_kwargs["implementation"],
                cellprob_thresholds=np.arange(0.2, 0.95, 0.05).tolist(),
                post_proc_rescale=merged.get("post_proc_rescale", None),
                validation=False,
                nd2_chan=merged.get("nd2_chan", None),
                nd2_rgb_index=merged.get("nd2_rgb_index", None),   
                exclude_rootnames=_as_list(merged.get("exclude_rootnames", [])),                
            )
                
            best_model_path = Path(full_model).resolve()
            best_threshold = best_t

            if has_large and large_split_dir is not None:
                ft_model_dir = model_root / "large_img_split"
                ft_output_dir = output_root / "large_img_split"
                ft_model_dir.mkdir(parents=True, exist_ok=True)
                ft_output_dir.mkdir(parents=True, exist_ok=True)

                ft_model = train_unet(
                    root_dir=str(large_split_dir),
                    model_path=str(ft_model_dir),
                    output_path=str(ft_output_dir),
                    batch_size=ft_batch_size,
                    learning_rate=finetune_lr,
                    number_non_improve=ft_non_improve,
                    starting_model=str(best_model_path),
                    **common_train_kwargs,
                )
                ft_best_t = test_unet(
                    model_path=ft_model,
                    root_dir=str(large_split_dir),
                    output_path=str(ft_output_dir),
                    aug_type=common_train_kwargs["aug_type"],
                    rgb_to_grey=common_train_kwargs["rgb_to_grey"],
                    batch_size=batch_size,
                    mask_type="tail",
                    implementation=common_train_kwargs["implementation"],
                    cellprob_thresholds=np.arange(0.2, 0.95, 0.05).tolist(),
                    validation=True,
                    post_proc_rescale=merged.get("post_proc_rescale", None),
                    nd2_chan=merged.get("nd2_chan", None),
                    nd2_rgb_index=merged.get("nd2_rgb_index", None), 
                    exclude_rootnames=_as_list(merged.get("exclude_rootnames", [])),                    
                )
                best_model_path = Path(ft_model).resolve()
                best_threshold = ft_best_t                
                      
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    return {
        "best_model_path": str(best_model_path),
        "best_test_loss": None,
        "best_score": None,
        "best_threshold": best_threshold,
        "mask_type": "tail",
        "root_dir": str(src_split_root),
        "tail_split_cutoff": split_cutoff,
        "tail_full_learning_rate": learning_rate,
        "tail_finetune_learning_rate": finetune_lr,
    }
    
def run_sweep(
    config_path: Path,
    summary_csv: Path,
    dry_run: bool = False,
) -> pd.DataFrame:
    exp = _load_json(config_path)
    if not isinstance(exp, dict):
        raise TypeError("Config must be a JSON object.")

    rows: List[Dict[str, Any]] = []
    exp_name = exp.get("dataset", "experiment")

    for combo_idx, combo in enumerate(_iter_combos(exp)):
        for variant in _iter_model_variants(exp, combo):
            variant_name = variant["variant_name"]
            run_tag = f"{exp_name}__combo_{combo_idx:03d}__{variant_name}"
            print(f"\\n[{run_tag}] running with combo={combo}")
            mask_type = str(variant["mask_type"]).lower()
            source_model_ref = variant["starting_model"]
            variant_defaults = _read_starting_model_defaults(source_model_ref)
            variant_defaults.update(
                _build_train_arg_overrides(
                    mask_type=mask_type,
                    exp=exp,
                )
            )            
            variant_exp = dict(variant_defaults)
            variant_exp.update(exp)
            variant_exp["mask_type"] = mask_type
            variant_exp["starting_model"] = variant["starting_model"]
            variant_exp["starting_model_hparams_only"] = _to_bool(variant.get("starting_model_hparams_only", False))
            variant_exp["starting_model"] = None if variant_exp["starting_model_hparams_only"] else source_model_ref
            variant_exp["exclude_rootnames"] = _as_list(variant.get("exclude_rootnames", []))            
            if mask_type == "tail":
                print(
                    "DEBUG variant:",
                    variant_name,
                    "hparams_only=",
                    variant_exp["starting_model_hparams_only"],
                    "starting_model=",
                    variant_exp["starting_model"]
                )              
                tail_result = _run_tail_combo(exp=variant_exp, combo=combo, run_tag=run_tag, dry_run=dry_run)
                result = {"exp_name": exp_name, "combo_idx": combo_idx, "variant_name": variant_name, **combo, **tail_result}
                rows.append(result)
                continue

            if mask_type == "hspc":
                if dry_run:
                    result = {
                        "exp_name": exp_name,
                        "combo_idx": combo_idx,
                        "variant_name": variant_name,
                        **combo,
                        "best_model_path": None,
                        "best_test_loss": None,
                        "best_score": None,
                        "best_threshold": None,
                    }
                    rows.append(result)
                    continue
                from zf_cht_cell_counter.deployed_loops.train import train_unet
                train_kwargs = _default_train_kwargs(
                    variant_exp,
                    combo,
                    create_dirs=True,
                    run_tag=run_tag,
                )
                best_model = Path(train_unet(**train_kwargs)).expanduser().resolve()
                run_meta = _read_run_json(best_model)
                result = {
                    "exp_name": exp_name,
                    "combo_idx": combo_idx,
                    "variant_name": variant_name,
                    **combo,
                    "best_model_path": str(best_model),
                    "best_test_loss": run_meta.get("best_test_loss"),
                    "best_score": run_meta.get("best_score"),
                    "best_threshold": run_meta.get("best_threshold"),
                    "mask_type": "hspc",
                    "root_dir": str(train_kwargs["root_dir"]),
                }
                rows.append(result)
                continue              

            if dry_run:
                result = {
                    "exp_name": exp_name,
                    "combo_idx": combo_idx,
                    "variant_name": variant_name,
                    **combo,
                    "best_model_path": None,
                    "best_test_loss": None,
                    "best_score": None,
                    "best_threshold": None,
                }
                rows.append(result)

    df = pd.DataFrame(rows)
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(summary_csv, index=False)

    if not df.empty and "best_test_loss" in df.columns:
        ranked = df.sort_values(by="best_test_loss", ascending=True, na_position="last")
        print("\\nTop runs by best_test_loss:")
        print(ranked.head(10).to_string(index=False))

    print(f"\\nSaved sweep summary: {summary_csv}")
    return df


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Sweep train_unet() over existing pre-split datasets (train/test already prepared). "
            "Any top-level scalar/list train_unet parameter can be swept automatically."
        )
    )
    p.add_argument("--config", required=True, type=Path, help="Path to sweep JSON config.")
    p.add_argument(
        "--summary_csv",
        type=Path,
        default=Path("sweep_summary.csv"),
        help="Output CSV path for all run results.",
    )
    p.add_argument("--dry_run", action="store_true", help="Print combinations without training.")
    return p

def main() -> None:
    args = build_parser().parse_args()
    run_sweep(
        config_path=args.config.expanduser().resolve(),
        summary_csv=args.summary_csv.expanduser().resolve(),
        dry_run=args.dry_run,
    )
    
if __name__ == "__main__":
    main()
