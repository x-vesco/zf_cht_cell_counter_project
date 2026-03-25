import argparse
import inspect
import itertools
import json
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List

import pandas as pd

from zf_cht_cell_counter.deployed_loops.run import run_unet
from zf_cht_cell_counter.deployed_loops.train import train_unet
from zf_cht_cell_counter.postproc.assemble import assemble_probs_per_dir


NON_SWEEP_KEYS = {
    "dataset",
    "run_validation",
    "validation_patch_dir",
    "validation_image_dir",
    "validation_cellprob_threshold",
    "cht_final_dim",
    "model_dir",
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
}

TRAIN_BOOL_KEYS = {"needs_interpol", "loss_cht_only", "loss_weightmap_use", "weighted_BCEWithLogitsLoss"}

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

def _default_train_kwargs(exp: Dict[str, Any], combo: Dict[str, Any], *, create_dirs: bool) -> Dict[str, Any]:
    merged = dict(exp)
    merged.update(combo)

    root_dir = Path(_required(exp, "root_dir")).expanduser().resolve()
    model_path = Path(_required(exp, "model_dir")).expanduser().resolve()
    output_path = Path(merged.get("output_dir", model_path)).expanduser().resolve()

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

def _read_run_json(model_ckpt: Path) -> Dict[str, Any]:
    run_json = model_ckpt.with_suffix("").as_posix().removesuffix("_ckpt") + ".json"
    return _load_json(Path(run_json))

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

    validation_root = train_kwargs["output_path"] / run_tag / "validation"
    validation_patch_dir = validation_root / "patches"
    validation_image_dir = validation_root / "crop_and_rotated"
    validation_output_dir = validation_root / "metrics"

    shutil.copytree(src_validation_patch_dir, validation_patch_dir, dirs_exist_ok=True)
    shutil.copytree(src_validation_image_dir, validation_image_dir, dirs_exist_ok=True)
    validation_output_dir.mkdir(parents=True, exist_ok=True)

    use_cell_med = exp.get("med_cell_area", run_meta.get("med_cell_area", 10))
    use_cell_p95 = exp.get("ninety_five_perc_area", run_meta.get("ninety_five_perc_area", 15))
    hspc_threshold = float(exp.get("validation_cellprob_threshold", run_meta.get("best_threshold", 0.5)))
    cht_final_dim = exp.get("cht_final_dim")
    if cht_final_dim is None:
        raise KeyError("cht_final_dim is required when run_validation=true (for assemble_probs_per_dir).")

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
        post_proc_rescale=train_kwargs["post_proc_rescale"],
    )

    validation_met_path = assemble_probs_per_dir(
        image_dir=validation_image_dir,
        patch_dir=validation_patch_dir,
        cht_final_dim=int(cht_final_dim),
        validation=True,
        cellprob_thresholds=[hspc_threshold],
        med_cell_area=use_cell_med,
        rgb_to_grey=train_kwargs["rgb_to_grey"],
        aug_type=train_kwargs["aug_type"],
        ninety_five_perc_area=use_cell_p95,
    )
    return {"validation_ap_metrics_csv": str(validation_met_path)}

def run_sweep(config_path: Path, summary_csv: Path, dry_run: bool = False) -> pd.DataFrame:
    exp = _load_json(config_path)
    if not isinstance(exp, dict):
        raise TypeError("Config must be a JSON object.")

    rows: List[Dict[str, Any]] = []
    exp_name = exp.get("dataset", "experiment")
    for combo_idx, combo in enumerate(_iter_combos(exp)):
        kwargs = _default_train_kwargs(exp, combo, create_dirs=(not dry_run))
        run_tag = f"{exp_name}__combo_{combo_idx:03d}"
        print(f"\\n[{run_tag}] running with combo={combo}")

        if dry_run:
            result = {
                "exp_name": exp_name,
                "combo_idx": combo_idx,
                **combo,
                "best_model_path": None,
                "best_test_loss": None,
                "best_score": None,
                "best_threshold": None,
            }
            rows.append(result)
            continue

        if not kwargs["root_dir"].is_dir():
            raise FileNotFoundError(
                f"Expected existing split root_dir with train/test folders, got: {kwargs['root_dir']}"
            )

        best_model = Path(train_unet(**kwargs)).resolve()
        run_meta = _read_run_json(best_model)
        val_meta = None
        if kwargs["mask_type"] != "hspc":
            val_meta = _run_validation_workspace(
                exp=exp,
                run_tag=run_tag,
                best_model=best_model,
                run_meta=run_meta,
                train_kwargs=kwargs,
            )

        result = {
            "exp_name": exp_name,
            "combo_idx": combo_idx,
            **combo,
            "best_model_path": str(best_model),
            "metric_csv": run_meta.get("metric_csv"),
            "best_test_loss": run_meta.get("best_test_loss"),
            "best_score": run_meta.get("best_score"),
            "best_threshold": run_meta.get("best_threshold"),
            "mask_type": kwargs["mask_type"],
            "root_dir": str(kwargs["root_dir"]),
            **(val_meta if val_meta is not None else {}),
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
    run_sweep(config_path=args.config.expanduser().resolve(), summary_csv=args.summary_csv.expanduser().resolve(), dry_run=args.dry_run)


if __name__ == "__main__":
    main()
