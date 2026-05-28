import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, Optional

TYPE_CODES = {"keyence": "k", "combined": "cb", "none": "none"}
CODE_TO_TYPE = {v: k for k, v in TYPE_CODES.items()}

N_TRAINS = (3, 6, 9)
PAIRINGS = (("keyence", "keyence"), ("combined", "keyence"), ("none", "none"))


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
        p for p in model_dir.rglob("*.json")
        if not p.name.endswith("training_summary.json")
    )
    if not candidates:
        return None

    best_unet = [p for p in candidates if p.name.startswith("best_Unet")]
    return (best_unet[0] if best_unet else candidates[0]).resolve()


def _run_dir_candidates(root: Path, dtype: str, n: int) -> Iterable[Path]:
    long_name = CODE_TO_TYPE.get(dtype, dtype)
    coded = TYPE_CODES.get(long_name, long_name)
    yield root / f"{coded}_{n}"
    yield root / f"{long_name}_{n}"


def _resolve_mask_root(root: Path, dtype: str, n: int, mask_type: str) -> Path:
    for run_dir in _run_dir_candidates(root, dtype, n):
        mask_dir = run_dir / mask_type
        if mask_dir.exists():
            return mask_dir
    raise FileNotFoundError(f"Could not locate {mask_type} dir for dtype={dtype}, n={n} under {root}")


def _resolve_ckpt_dir(root: Path, dtype: str, n: int, mask_type: str) -> Path:
    """Resolve mask directory and search it recursively for checkpoints.

    This intentionally avoids strict run-folder assumptions and supports any
    nested directory structure under <run>/<mask_type>/.
    """
    return _resolve_mask_root(root, dtype, n, mask_type)


def build_alt_json(geom_config_path: Path, shared_root: Path) -> Dict[str, Dict[str, str]]:
    """Build combo keys from single-type runs under shared_root."""
    mapping: Dict[str, Dict[str, str]] = {}

    for hspc_type, cht_type in PAIRINGS:
        for n in N_TRAINS:
            key = f"{hspc_type}-{cht_type}_{n}"
            
            try:
                hspc_dir = _resolve_ckpt_dir(shared_root, hspc_type, n, "hspc")
                tail_dir = _resolve_ckpt_dir(shared_root, cht_type, n, "tail")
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
    p = argparse.ArgumentParser(description="Create one alt_json per model combination from single run dirs.")
    p.add_argument("--geom_config_path", type=Path, required=True)
    p.add_argument("--shared_root", type=Path, required=True, help="Root containing k_2/cb_2/none_2 run folders.")
    p.add_argument("--alt_json_dir", type=Path, required=True, help="Directory where per-combination alt_json files are written.")
    args = p.parse_args()

    mapping = build_alt_json(args.geom_config_path, args.shared_root)
    _write_alt_json_dir(mapping, args.alt_json_dir)
    print(f"Wrote {len(mapping)} alt_json files to: {args.alt_json_dir}")

if __name__ == "__main__":
    main()
