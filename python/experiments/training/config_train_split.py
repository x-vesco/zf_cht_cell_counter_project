import argparse
import json
import random
from pathlib import Path
from typing import Iterable
from zf_cht_cell_counter.config.model_setup import apply_model_overrides
from zf_cht_cell_counter.cli.run_count import RGB_TO_GREY_CHOICES
import os

IMG_EXTS = {".png", ".npy", ".nd2", ".tif", ".tiff", ".jpg", ".jpeg"}
MASK_SUFFIXES = ("_mask", "_seg", "_weight", "_cellseg", "_full", "_norm")

to_postproc = {
  "keyence": 64,
  "combined": 128,
  "none": None
}
def _normalize_stem(name: str) -> str:
    p = Path(name)
    stem = p.stem
    for suf in MASK_SUFFIXES:
        if stem.endswith(suf):
            return stem[: -len(suf)]
    return stem


def _list_roots(split_dir: Path) -> list[str]:
    roots = set()
    if not split_dir.is_dir():
        return []
    for fp in split_dir.iterdir():
        if not fp.is_file():
            continue
        if fp.suffix.lower() not in IMG_EXTS and fp.suffix.lower() != ".json":
            continue
        roots.add(_normalize_stem(fp.name))
    return sorted(roots)

def _variant_block(starting_models: Iterable[str], n_train: int, excluded: list[str]) -> list[dict]:
    out = []
    for sm in starting_models:
        out.append(
            {
                "name": f"{sm}_n{n_train}",
                "starting_model": sm,
                "exclude_rootnames": excluded,
            }
        )
    return out


def _model_code(name: str) -> str:
    n = name.strip().lower()
    mapping = {
        "keyence": "k",
        "combined": "cb",
        "chem_screen": "cs",
        "none": "none",
    }
    return mapping.get(n, n)

def _lr_code(learning_rate: float | None) -> str:
    if learning_rate is None:
        return ""
    # Compact filesystem/key-safe scientific notation, e.g. 0.00003 -> lr3em05.
    return "lr" + f"{learning_rate:.0e}".replace("-", "m").replace("+", "").replace(".", "p")

def _append_lr_to_key(run_key: str, learning_rate: float | None) -> str:
    lr_code = _lr_code(learning_rate)
    return run_key if not lr_code else f"{run_key}_{lr_code}"

def main() -> None:
    p = argparse.ArgumentParser(
        description="Generate sweep_train_splits JSON(s) for fixed val/test few-shot experiments."
    )
    p.add_argument("--output_dir", required=True, type=Path, help="Where JSON config files will be written.")
    p.add_argument("--root_dir", type=str, default=None, help="root_dir value to place into JSON (defaults to --split_root parent).")
    p.add_argument("--model_dir", required=True, type=str, help="model_dir value for sweep_train_splits configs.")
    p.add_argument("--output_path", required=True, type=str, help="output_path value for sweep_train_splits configs.")
    p.add_argument("--geom_config", type=str, default=None, help="Optional geom_config path to include.")
    p.add_argument("--n_train", nargs="+", type=int, default=[2, 4, 6, 8, 10, 12])
    p.add_argument("--hspc_starting_models", nargs="+", default=["keyence", "combined", "none"])
    p.add_argument("--cht_starting_models", nargs="+", default=["keyence", "combined", "none"])
    p.add_argument("--seed", type=int, default=20)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--number_non_improve", type=int, default=10)
    p.add_argument("--cht_nd2_chan", default="R")
    p.add_argument("--hspc_nd2_chan", default="G")
    p.add_argument("--nd2_rgb_index", default="GR")
    p.add_argument("--hspc_rgb_to_grey_override", default=None, choices=RGB_TO_GREY_CHOICES)
    p.add_argument("--cht_rgb_to_grey_override", default=None, choices=RGB_TO_GREY_CHOICES)  
    p.add_argument(
        "--learning_rates",
        nargs="+",
        type=float,
        default=None,
        help=(
            "Optional fallback one-or-more learning rates for all starting models. "
            "Use --none_learning_rates and --non_none_learning_rates to set separate grids."
        ),
    )
    p.add_argument(
        "--none_learning_rates",
        nargs="+",
        type=float,
        default=None,
        help="Optional learning-rate grid for runs with starting_model=None.",
    )
    p.add_argument(
        "--non_none_learning_rates",
        "--pretrained_learning_rates",
        nargs="+",
        type=float,
        default=None,
        help="Optional learning-rate grid for runs with a non-None/pretrained starting model.",
        )
    args = p.parse_args()
    root_dir = Path(args.root_dir).expanduser().resolve()
    split_root = root_dir / "all_img_split"
    train_roots = _list_roots(split_root / "train")
    val_roots = _list_roots(split_root / "validation")
    test_roots = _list_roots(split_root / "test")

    if not train_roots:
        raise ValueError(f"No train roots found in: {split_root / 'train'}")

    rng = random.Random(args.seed)
    ordered_train_roots = train_roots.copy()
    rng.shuffle(ordered_train_roots)

    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    default_learning_rate_grid = None if args.learning_rates is None else list(args.learning_rates)
    none_learning_rate_grid = (
        default_learning_rate_grid
        if args.none_learning_rates is None
        else list(args.none_learning_rates)
    )
    non_none_learning_rate_grid = (
        default_learning_rate_grid
        if args.non_none_learning_rates is None
        else list(args.non_none_learning_rates)
    )

    def learning_rates_for_starting_model(starting_model_name: str) -> list[float | None]:
        grid = none_learning_rate_grid if starting_model_name == "none" else non_none_learning_rate_grid
        return [None] if grid is None else list(grid)

    def learning_rate_field(learning_rate: float | None) -> dict[str, float]:
        return {"learning_rate": learning_rate} if learning_rate is not None else {}
      
    manifest = {
        "seed": args.seed,
        "train_roots": train_roots,
        "ordered_train_roots": ordered_train_roots,
        "validation_roots": val_roots,
        "test_roots": test_roots,
        "n_train": args.n_train,
        "learning_rates": {
            "default": default_learning_rate_grid,
            "none": none_learning_rate_grid,
            "non_none": non_none_learning_rate_grid,
        },        
    }

    for n in args.n_train:
        if n < 1:
            raise ValueError("n_train values must be >= 1")
        if n > len(ordered_train_roots):
            raise ValueError(f"n_train={n} exceeds available train roots={len(ordered_train_roots)}")

        included = ordered_train_roots[:n]
        excluded = [r for r in train_roots if r not in included]
        for sm in args.cht_starting_models:
            d = {
                "bundle_json": None,
                "manifest_hspc": None,
                "manifest_cht": None,
                "model_hspc": None,
                "model_cht": None,
                "model_cht_large": None,
                "model_cht_between": None,
            }
            if sm == "none":
                cht_sm = None
            else:
                model_dict = apply_model_overrides(d, cht_img_type = sm, hspc_img_type = sm)
                cht_sm = model_dict["model_cht"]
            sm_code = _model_code(sm)
            mt = "tail"
            base_run_key = f"{sm_code}_{n}"
            for learning_rate in learning_rates_for_starting_model(sm):
                run_key = _append_lr_to_key(base_run_key, learning_rate)
                config = {
                    "dataset": f"{run_key}_{mt}",
                    "root_dir": str(root_dir),
                    "model_dir": str(Path(args.model_dir) / run_key / mt),
                    "output_dir": str(Path(args.output_path) / run_key / mt),
                    "mask_type": mt,
                    "epochs": args.epochs,
                    "number_non_improve": args.number_non_improve,
                    **learning_rate_field(learning_rate),
                    "nd2_chan": args.cht_nd2_chan,
                    "nd2_rgb_index": args.nd2_rgb_index,
                    "cht_rgb_to_grey_override": args.cht_rgb_to_grey_override,
                    "hspc_rgb_to_grey_override": args.hspc_rgb_to_grey_override,
                    "model_variants": [
                        {
                            "name": f"{run_key}_{mt}",
                            "starting_model": cht_sm,
                            "exclude_rootnames": excluded,
                            "mask_type": mt,
                        }
                    ],
                }
                if args.geom_config is not None:
                    config["geom_config"] = args.geom_config
                with (out_dir / f"{run_key}_{mt}.json").open("w", encoding="utf-8") as f:
                    json.dump(config, f, indent=2)
                    
        for sm in args.hspc_starting_models:
            d = {
                "bundle_json": None,
                "manifest_hspc": None,
                "manifest_cht": None,
                "model_hspc": None,
                "model_cht": None,
                "model_cht_large": None,
                "model_cht_between": None,
            }
            if sm == "none":
                hspc_sm = None
            else:
                model_dict = apply_model_overrides(d, cht_img_type = sm, hspc_img_type = sm)
                hspc_sm = model_dict["model_hspc"]
            sm_code = _model_code(sm)
            mt = "hspc"
            base_run_key = f"{sm_code}_{n}"
            for learning_rate in learning_rates_for_starting_model(sm):
                run_key = _append_lr_to_key(base_run_key, learning_rate)
                config = {
                    "dataset": f"{run_key}_{mt}",
                    "root_dir":  str(root_dir),
                    "model_dir": str(Path(args.model_dir) / run_key / mt),
                    "output_dir": str(Path(args.output_path) / run_key / mt),
                    "mask_type": mt,
                    "epochs": args.epochs,
                    "number_non_improve": args.number_non_improve,
                    **learning_rate_field(learning_rate),
                    "nd2_chan": args.hspc_nd2_chan,
                    "nd2_rgb_index": args.nd2_rgb_index,
                    "post_proc_rescale": to_postproc[sm],
                    "cht_rgb_to_grey_override": args.cht_rgb_to_grey_override,
                    "hspc_rgb_to_grey_override": args.hspc_rgb_to_grey_override,
                    "model_variants": [
                        {
                            "name": f"{run_key}_{mt}",
                            "starting_model": hspc_sm,
                            "exclude_rootnames": excluded,
                            "mask_type": mt,
                        }
                    ],
                }
                if args.geom_config is not None:
                    config["geom_config"] = args.geom_config
                with (out_dir / f"{run_key}_{mt}.json").open("w", encoding="utf-8") as f:
                    json.dump(config, f, indent=2)
                    
    with (out_dir / "fewshot_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote sweep config(s) to: {out_dir}")
    print(f"Saved split/ordering manifest: {out_dir / 'fewshot_manifest.json'}")

if __name__ == "__main__":
    main()
