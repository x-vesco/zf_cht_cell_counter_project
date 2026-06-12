import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict, Dict, Iterable, List, Optional, Sequence, Tuple

TYPE_CODES = {"keyence": "k", "combined": "cb", "none": "none"}
CODE_TO_TYPE = {v: k for k, v in TYPE_CODES.items()}

N_TRAINS = (2,4,6,8,10,12)
PAIRINGS = (("keyence", "keyence"), ("combined", "keyence"), ("none", "none"))
RUN_DIR_RE = re.compile(
    r"^(?P<dtype>keyence|combined|none|k|cb)_(?P<n>\d+)(?:_lr(?P<lr>.+))?$"
)
LR_COMBO_RE = re.compile(r"^hspc_(?P<hspc>.+)_cht_(?P<cht>.+)$")
RunIndex = Dict[Tuple[str, int, Optional[str]], List[Path]]
LrCombo = Tuple[str, str]

def _select_model_json(model_dir: Path) -> Optional[Path]:
    """
    Pick a model json from `model_dir` using heuristic:
      1) ignore files ending with `training_summary.json`
      2) prefer filenames starting with `best_Unet`
      3) otherwise return first remaining json (sorted)
    """
    if not model_dir.is_dir():
        return None
    candidates = sorted(
        p
        for p in model_dir.rglob("*.json")
        if not p.name.endswith("training_summary.json")
    )
    if not candidates:
        return None
    best_unet = [p for p in candidates if p.name.startswith("best_Unet")]
    return (best_unet[0] if best_unet else candidates[0]).resolve()

def _parse_run_dir_name(path: Path) -> Optional[Tuple[str, int, Optional[str]]]:
    match = RUN_DIR_RE.match(path.name)
    if match is None:
        return None

    raw_dtype = match.group("dtype")
    dtype = CODE_TO_TYPE.get(raw_dtype, raw_dtype)
    return dtype, int(match.group("n")), match.group("lr")

def _build_run_index(root: Path) -> RunIndex:
    index: DefaultDict[Tuple[str, int, Optional[str]], List[Path]] = defaultdict(list)
    if not root.is_dir():
        return {}

    for child in sorted(p for p in root.iterdir() if p.is_dir()):
        parsed = _parse_run_dir_name(child)
        if parsed is not None:
            index[parsed].append(child)

    return dict(index)

def _discover_n_trains(
    index: RunIndex, fallback: Sequence[int] = N_TRAINS
) -> Tuple[int, ...]:
    discovered = sorted({n for _, n, _ in index})
    return tuple(discovered) if discovered else tuple(fallback)

def _run_dir_candidates(
    root: Path, dtype: str, n: int, lr: Optional[str] = None
) -> Iterable[Path]:
    long_name = CODE_TO_TYPE.get(dtype, dtype)
    coded = TYPE_CODES.get(long_name, long_name)
    suffix = f"_lr{lr}" if lr else ""
    yield root / f"{coded}_{n}{suffix}"
    yield root / f"{long_name}_{n}{suffix}"


def _format_lr_combo_dir(hspc_lr: str, cht_lr: str) -> str:
    return f"hspc_{hspc_lr}_cht_{cht_lr}"


def _parse_lr_combo(raw_combo: str) -> LrCombo:
    raw_combo = raw_combo.strip()
    match = LR_COMBO_RE.match(raw_combo)
    if match is not None:
        return match.group("hspc"), match.group("cht")

    if ":" in raw_combo:
        hspc_lr, cht_lr = raw_combo.split(":", 1)
    elif "," in raw_combo:
        hspc_lr, cht_lr = raw_combo.split(",", 1)
    else:
        hspc_lr = cht_lr = raw_combo

    hspc_lr = hspc_lr.strip()
    cht_lr = cht_lr.strip()
    if not hspc_lr or not cht_lr:
        raise argparse.ArgumentTypeError(
            "Learning-rate combos must be '<hspc_lr>:<cht_lr>', "
            "'hspc_<hspc_lr>_cht_<cht_lr>', or a single lr used for both."
        )
    return hspc_lr, cht_lr


def _discover_lr_combos(
    index: RunIndex, cross_lr_combos: bool = False
) -> Tuple[LrCombo, ...]:
    lrs = sorted({lr for _, _, lr in index if lr is not None})
    if cross_lr_combos:
        combos = [(hspc_lr, cht_lr) for hspc_lr in lrs for cht_lr in lrs]
    else:
        combos = [(lr, lr) for lr in lrs]
    return tuple(combos)


def _resolve_run_dir(
    root: Path,
    dtype: str,
    n: int,
    lr: Optional[str] = None,
    run_index: Optional[RunIndex] = None,
) -> Path:
    long_name = CODE_TO_TYPE.get(dtype, dtype)
    key = (long_name, n, lr)

    if run_index is not None and key in run_index:
        return run_index[key][0]

    for run_dir in _run_dir_candidates(root, long_name, n, lr):
        if run_dir.exists():
            return run_dir

    lr_msg = f", lr={lr}" if lr is not None else ""
    raise FileNotFoundError(
        f"Could not locate run dir for dtype={dtype}, n={n}{lr_msg} under {root}"
    )
    
def _resolve_mask_root(
    root: Path,
    dtype: str,
    n: int,
    mask_type: str,
    lr: Optional[str] = None,
    run_index: Optional[RunIndex] = None,
) -> Path:
    run_dir = _resolve_run_dir(root, dtype, n, lr, run_index)
    mask_dir = run_dir / mask_type
    if mask_dir.exists():
        return mask_dir
    lr_msg = f", lr={lr}" if lr is not None else ""
    raise FileNotFoundError(
        f"Could not locate {mask_type} dir for dtype={dtype}, n={n}{lr_msg} under {root}"
    )

def _resolve_ckpt_dir(
    root: Path,
    dtype: str,
    n: int,
    mask_type: str,
    lr: Optional[str] = None,
    run_index: Optional[RunIndex] = None,
) -> Path:
    """Resolve mask directory and search it recursively for checkpoints.

    This intentionally avoids strict run-folder assumptions and supports any
    nested directory structure under <run>/<mask_type>/.
    """
    return _resolve_mask_root(root, dtype, n, mask_type, lr, run_index)

def build_alt_json(
    geom_config_path: Path,
    shared_root: Path,
    n_trains: Optional[Sequence[int]] = None,
    hspc_lr: Optional[str] = None,
    cht_lr: Optional[str] = None,
    run_index: Optional[RunIndex] = None,
) -> Dict[str, Dict[str, str]]:
    """Build combo keys from single-type runs under shared_root."""
    mapping: Dict[str, Dict[str, str]] = {}
    run_index = run_index if run_index is not None else _build_run_index(shared_root)
    resolved_n_trains = (
        tuple(n_trains) if n_trains is not None else _discover_n_trains(run_index)
    )
    
    for hspc_type, cht_type in PAIRINGS:
        for n in resolved_n_trains:
            key = f"{hspc_type}-{cht_type}_{n}"
            
            try:
                hspc_dir = _resolve_ckpt_dir(
                    shared_root, hspc_type, n, "hspc", hspc_lr, run_index
                )
                tail_dir = _resolve_ckpt_dir(
                    shared_root, cht_type, n, "tail", cht_lr, run_index
                )
            except FileNotFoundError as e:
                print(f"[skip] {key}: {e}")
                continue
            
            hspc_json = _select_model_json(hspc_dir)
            tail_json = _select_model_json(tail_dir)
            
            if hspc_json is None or tail_json is None:
                print(
                    f"[skip] {key}: could not resolve model jsons "
                    f"hspc={hspc_dir}, tail={tail_dir}"
                )
                continue
              
            mapping[key] = {
                "model_hspc": str(hspc_json),
                "model_cht": str(tail_json),
                "manifest_hspc": str(geom_config_path.resolve()),
                "manifest_cht": str(geom_config_path.resolve()),
            }

    return mapping

def _write_alt_json_dir(mapping: Dict[str, Dict[str, str]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, payload in sorted(mapping.items()):
        out_path = out_dir / f"{key}.json"
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

def main() -> None:
    p = argparse.ArgumentParser(
        description="Create one alt_json per model combination from single run dirs."
    )
    p.add_argument("--geom_config_path", type=Path, required=True)
    p.add_argument(
        "--shared_root",
        type=Path,
        required=True,
        help="Root containing k_2/cb_2/none_2 run folders.",
    )
    p.add_argument(
        "--alt_json_dir",
        type=Path,
        required=True,
        help="Directory where per-combination alt_json files are written.",
    )
    p.add_argument(
        "--n_trains",
        type=int,
        nargs="+",
        default=None,
        help="Optional training-set sizes to build. Defaults to values discovered from shared_root, or 2 4 6 8 10 12 if none are found.",
    )
    p.add_argument(
        "--use_lr",
        action="store_true",
        help="Match run folders that include a _lr<learning_rate> suffix and write one config subdirectory per lr combo.",
    )
    p.add_argument(
        "--lr_combos",
        type=_parse_lr_combo,
        nargs="+",
        default=None,
        help=(
            "Learning-rate combos to build when --use_lr is set. Accepts '<hspc_lr>:<cht_lr>', "
            "'hspc_<hspc_lr>_cht_<cht_lr>', or a single lr used for both. "
            "If omitted, same-lr combos are discovered from shared_root."
        ),
    )
    p.add_argument(
        "--cross_lr_combos",
        action="store_true",
        help="With --use_lr and no --lr_combos, build every discovered hspc lr x cht lr combo instead of same-lr combos only.",
    )
    args = p.parse_args()
    run_index = _build_run_index(args.shared_root)
    n_trains = (
        tuple(args.n_trains)
        if args.n_trains is not None
        else _discover_n_trains(run_index)
    )

    if args.use_lr:
        lr_combos = (
            tuple(args.lr_combos)
            if args.lr_combos is not None
            else _discover_lr_combos(run_index, args.cross_lr_combos)
        )
        if not lr_combos:
            raise SystemExit(
                f"No _lr<learning_rate> run folders were found under: {args.shared_root}"
            )

        total_written = 0
        for hspc_lr, cht_lr in lr_combos:
            mapping = build_alt_json(
                args.geom_config_path,
                args.shared_root,
                n_trains=n_trains,
                hspc_lr=hspc_lr,
                cht_lr=cht_lr,
                run_index=run_index,
            )
            out_dir = args.alt_json_dir / _format_lr_combo_dir(hspc_lr, cht_lr)
            _write_alt_json_dir(mapping, out_dir)
            total_written += len(mapping)
            print(f"Wrote {len(mapping)} alt_json files to: {out_dir}")
        print(
            f"Wrote {total_written} total alt_json files across {len(lr_combos)} learning-rate combo dirs."
        )
        return

    mapping = build_alt_json(
        args.geom_config_path, args.shared_root, n_trains=n_trains, run_index=run_index
    )    
    _write_alt_json_dir(mapping, args.alt_json_dir)
    print(f"Wrote {len(mapping)} alt_json files to: {args.alt_json_dir}")

if __name__ == "__main__":
    main()
