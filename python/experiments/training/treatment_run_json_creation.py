from pathlib import Path
from typing import Any, Dict, Optional, Union, Literal, Tuple, Mapping, Sequence, List
import json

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
        p for p in model_dir.glob("*.json")
        if not p.name.endswith("training_summary.json")
    )
    if not candidates:
        return None

    best_unet = [p for p in candidates if p.name.startswith("best_Unet")]
    return (best_unet[0] if best_unet else candidates[0]).resolve()

def build_treatment_model_manifest_jsons(
    search_root: Union[str, Path],
    treatment_names: Sequence[str],
    manifest_hspc: Union[str, Path],
    manifest_cht: Union[str, Path],
) -> List[Path]:
    """
    For each treatment in `treatment_names`, search inside `search_root` for:
      - directory ending with `{treatment}_cht`
      - directory ending with `{treatment}_hspc`
    Then resolve model jsons:
      - model_cht from `<treatment>_cht/full_img_split`
      - model_cht_large from `<treatment>_cht/large_img_split`
      - model_hspc from `<treatment>_hspc`
    using `_select_model_json`, and write `<treatment>.json` in `search_root`.
    """
    root = Path(search_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"search_root does not exist: {root}")

    written_files: List[Path] = []
    for treatment in treatment_names:
        t = treatment.strip()
        if not t:
            continue

        cht_suffix = f"{t}_cht"
        hspc_suffix = f"{t}_hspc"

        cht_dirs = sorted(p for p in root.rglob("*") if p.is_dir() and p.name.endswith(cht_suffix))
        hspc_dirs = sorted(p for p in root.rglob("*") if p.is_dir() and p.name.endswith(hspc_suffix))

        cht_dir = cht_dirs[0] if cht_dirs else None
        hspc_dir = hspc_dirs[0] if hspc_dirs else None

        model_cht = _select_model_json(cht_dir / "full_img_split") if cht_dir else None
        model_cht_large = _select_model_json(cht_dir / "large_img_split") if cht_dir else None
        model_hspc = _select_model_json(hspc_dir) if hspc_dir else None

        payload = {
            "manifest_hspc": str(Path(manifest_hspc).expanduser().resolve()),
            "model_hspc": str(model_hspc) if model_hspc else None,
            "manifest_cht": str(Path(manifest_cht).expanduser().resolve()),
            "model_cht": str(model_cht) if model_cht else None,
            "model_cht_large": str(model_cht_large) if model_cht_large else None,
        }

        out_path = root / f"{t}.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.write("\n")
        written_files.append(out_path)

    return written_files

mfst_hspc = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/chem_screen/geom_config.json").expanduser().resolve() 
mfst_cht = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/chem_screen/geom_config.json").expanduser().resolve()
swp_path = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/own_lab_sweep/chem_screen/treatment_sweep_upd").expanduser().resolve()
gpu0_swp = swp_path / "gpu0"
gpu1_swp = swp_path / "gpu1"
gpu0_tr = ["ibrutinib", "quizartinib"]
gpu1_tr = ["crenolanib", "dactinomycin", "gilteritinib"]

build_treatment_model_manifest_jsons(
    search_root=gpu0_swp,
    treatment_names=gpu0_tr,
    manifest_hspc=mfst_hspc,
    manifest_cht=mfst_cht,
    )

build_treatment_model_manifest_jsons(
    search_root=gpu1_swp,
    treatment_names=gpu1_tr,
    manifest_hspc=mfst_hspc,
    manifest_cht=mfst_cht,
    )
