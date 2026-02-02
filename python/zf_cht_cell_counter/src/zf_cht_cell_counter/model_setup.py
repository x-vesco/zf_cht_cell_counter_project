from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Union, Literal, Tuple, Mapping
import json

KEYENCE_GLOBAL_DEFAULT = {
  "manifest_hspc": "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/mip_keyence_loop_complete/normalize_originalX3e-4Xstdgreyconv/train_zebrafish_counter_01_18_2026.json",
  "model_hspc": "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/mip_keyence_loop_complete/normalize_originalX3e-4Xstdgreyconv/best_stdgreyconv_normalize_original_01_18_2026_patches_normalize_originalX3e-4Xstdgreyconv_weight_hspc.json",
  "manifest_cht": "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/mip_keyence_loop_complete/normalize_originalX3e-4Xstdgreyconv/train_zebrafish_counter_01_18_2026.json",
  "model_cht": "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/mip_keyence_loop_complete/normalize_originalX3e-4Xstdgreyconv/best_stdgreyconv_normalize_original_01_18_2026_full_img_split_weight_tail.json"
}

CS_GLOBAL_DEFAULT = {
  "manifest_hspc": "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/chemscreen_loop_complete/pick_redXoriginalX0.00003/train_zebrafish_counter_01_20_2026.json",
  "model_hspc": "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/chemscreen_loop_complete/pick_redXoriginalX0.00003/best_pick_red_original_01_20_2026_patches_pick_redXoriginalX0.00003_weight_hspc.json",
  "manifest_cht": "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/chemscreen_loop_complete/pick_redXoriginalX0.00003/train_zebrafish_counter_01_20_2026.json",
  "model_cht": "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/chemscreen_loop_complete/pick_redXoriginalX0.00003/best_pick_red_original_01_20_2026_full_img_split_weight_tail.json",
  "model_cht_large": "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/chemscreen_loop_complete/pick_redXoriginalX0.00003/best_pick_red_original_01_20_2026_full_img_split_weight_tail.json"
}

COMBINED_GLOBAL_DEFAULT = {
  "manifest_hspc": "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/comb_all_stch/output/normalize_original__stdgreyconv/test.json",
  "model_hspc": "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/comb_all_stch/output/normalize_original__stdgreyconv/best_stdgreyconv_normalize_original_0.0003_01272026_patches_comb_all_stch_weight_hspc.json"
}

HF_ID_DEFAULT = "x-vesco"
HF_REPO_DEFAULT = "zf_cell_counter"
MODEL_ROOT_DEFAULT = Path('/workspace/ai_imaging_models/models')

ModelKind = Literal["cht", "hspc"]
@dataclass(frozen=True)
class ModelMeta:
    kind: ModelKind

    checkpoint_path: Optional[Path]
    architecture: Optional[str]
    aug_type: Optional[str]
    rgb_to_grey: Optional[str]
    cellprob_threshold: Optional[float]
    train_dim: Optional[Union[int, Dict[str, int]]]

    patch_height: Optional[int] = None
    med_cell_area: Optional[float] = None
    ninety_five_perc_area: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)

def _truthy_path(x: Any) -> bool:
    return isinstance(x, str) and x.strip().lower() not in ("", "none", "null")

def has_usable_cht_large(bundle: Mapping[str, Any], 
                         model_dict_name: str) -> bool:
    m = bundle.get(model_dict_name)
    if not isinstance(m, dict):
        return False
    ## signal for if used
    if m.get("used") is True:
        return True
    return False

from dataclasses import replace

def override_modelmeta_from_args(meta: ModelMeta, args, *, name: str) -> ModelMeta:
    """
    If a ModelMeta field is None, fill it from args for the corresponding model (cht or hspc).
    Does NOT overwrite existing non-None values in meta.
    """
    if meta is None:
        return meta

    if meta.kind == "cht":
        aug = getattr(args, "cht_aug_type", None)
        rgb = getattr(args, "cht_rgb_to_grey", None) or getattr(args, "rgb_to_grey", None)
        arch = getattr(args, "cht_model_architecture", None)
    elif meta.kind == "hspc":
        aug = getattr(args, "hspc_aug_type", None)
        rgb = getattr(args, "hspc_rgb_to_grey", None) or getattr(args, "rgb_to_grey", None)
        arch = getattr(args, "hspc_model_architecture", None)
    else:
        return meta

    # normalize "none" strings if any slipped through
    def nn(x):
        return None if (isinstance(x, str) and x.lower() == "none") else x

    aug, rgb, arch = nn(aug), nn(rgb), nn(arch)

    updates = {}
    if meta.aug_type is None and aug is not None:
        updates["aug_type"] = str(aug)
    if meta.rgb_to_grey is None and rgb is not None:
        updates["rgb_to_grey"] = str(rgb)
    if meta.architecture is None and arch is not None:
        updates["architecture"] = str(arch)

    if not updates:
        return meta

    # noting what was overwritten
    extra = dict(meta.extra or {})
    extra.update({"overridden_from_args": True, "name": name})
    updates["extra"] = extra

    return replace(meta, **updates)

def get_cached_file(
    model_pth: Optional[Union[str, Path]] = None,
    *,
    model_root: Union[str, Path],
    hf_id: str,
    hf_repo: str,
) -> Optional[Path]:
    """
    Resolve a model file path by checking:
      1) the provided path (if exists)
      2) model_root / filename
      3) download from Hugging Face Hub into cache

    Returns:
      Path to resolved file, or None if model_pth is None.
    """
    from huggingface_hub import hf_hub_download
    
    if model_pth is None:
        return None
    model_root_p = Path(model_root).expanduser().resolve()

    # normalize model_pth to a Path
    p = Path(model_pth).expanduser()
    if p.exists():
        return p.resolve()

    model_name = p.name  # filename only
    candidate = (model_root_p / model_name)
    if candidate.exists():
        return candidate.resolve()

    # download via HF Hub (cached by huggingface_hub)
    downloaded = hf_hub_download(
        repo_id=f"{hf_id}/{hf_repo}",
        filename=model_name,
    )
    return Path(downloaded).resolve()

from typing import Any, Dict

def pipeline_manifest_creator(
    args,
    KEYENCE_GLOBAL: dict,
    CS_GLOBAL: dict,
    COMBINED_GLOBAL: dict,
) -> Dict[str, Any]:
    d: Dict[str, Any] = {
        "bundle_json": None,
        "manifest_hspc": None,
        "manifest_cht": None,
        "model_hspc": None,
        "model_cht": None,
        "model_cht_large": None,
        "model_cht_between": None,
    }

    img_type = getattr(args, "img_type", None)


    #  run_unet style selection by img_type
    if img_type:
        if img_type == "self_trained":
            d["bundle_json"] = getattr(args, "json_path", None)
            d["manifest_hspc"] = getattr(args, "json_path", None)
            d["manifest_cht"]  = getattr(args, "json_path", None)
            return d

        if img_type == "keyence":
            d.update(KEYENCE_GLOBAL)
            return d

        if img_type == "chem_screen":
            d.update(CS_GLOBAL)
            d.setdefault("model_cht_large", CS_GLOBAL.get("model_cht_large"))
            return d

        if img_type == "combined":
            d.update(COMBINED_GLOBAL)
            d["manifest_cht"] = {
                "small": KEYENCE_GLOBAL.get("manifest_cht"),
                "large": CS_GLOBAL.get("manifest_cht"),
            }
            d["model_cht"] = KEYENCE_GLOBAL.get("model_cht")
            d["model_cht_between"] = CS_GLOBAL.get("model_cht")
            d["model_cht_large"] = CS_GLOBAL.get("model_cht_large")
            return d

        raise ValueError(f"Unsupported img_type: {img_type!r}")

    # For finetune.py
    for attr in ("cht_starting_model", "hspc_starting_model"):
        if not hasattr(args, attr):
            raise AttributeError(f"args is missing '{attr}' (did you add it to build_parser?)")

    def _normalize_none(x):
        # treat literal "none" same as None
        return None if (x is None or str(x).strip().lower() == "none") else x

    cht_sm  = _normalize_none(getattr(args, "cht_starting_model", None))
    hspc_sm = _normalize_none(getattr(args, "hspc_starting_model", None))

    CHT_REL_DIR = None
    HSPC_REL_DIR = None

    if cht_sm == "keyence":
        CHT_REL_DIR = KEYENCE_GLOBAL
    elif cht_sm == "chem_screen":
        CHT_REL_DIR = CS_GLOBAL

    if hspc_sm == "keyence":
        HSPC_REL_DIR = KEYENCE_GLOBAL
    elif hspc_sm == "chem_screen":
        HSPC_REL_DIR = CS_GLOBAL
    elif hspc_sm == "combined":
        HSPC_REL_DIR = COMBINED_GLOBAL

    if CHT_REL_DIR is not None:
        d["model_cht"] = CHT_REL_DIR.get("model_cht")
        d["manifest_cht"] = CHT_REL_DIR.get("manifest_cht")
        d["model_cht_large"] = CHT_REL_DIR.get("model_cht_large")  # may be None, that's fine

    if HSPC_REL_DIR is not None:
        d["model_hspc"] = HSPC_REL_DIR.get("model_hspc")
        d["manifest_hspc"] = HSPC_REL_DIR.get("manifest_hspc")

    return d

@dataclass(frozen=True)
class GeometryMeta:
    cht_final_dim: Union[int, Dict[str, int]]
    cutoff: Optional[Union[int, Tuple[int, int]]] = None
    patch_height: Optional[int] = None

@dataclass(frozen=True)
class PipelineCfg:
    cht: ModelMeta                 # "small" CHT model
    hspc: ModelMeta
    geometry: GeometryMeta

    cht_between: Optional[ModelMeta] = None
    cht_large: Optional[ModelMeta] = None

    split_small_dir: Optional[str] = None
    split_between_dir: Optional[str] = None
    split_large_dir: Optional[str] = None

ModelKind = Literal["cht", "hspc"]

def _read_json(p: Path) -> dict:
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)

def _to_int_or_none(x, *, name: str):
    if x is None:
        return None
    if isinstance(x, bool):
        raise TypeError(f"{name} must be int/None, got bool {x!r}")
    if isinstance(x, int):
        return x
    try:
        return int(x)
    except (TypeError, ValueError):
        raise TypeError(f"{name} must be int or None, got {x!r}")

def _parse_cutoff(x, *, name: str):
    if x is None:
        return None
    if isinstance(x, list):
        x = tuple(x)
    if isinstance(x, tuple):
        return tuple(_to_int_or_none(v, name=name) for v in x)
    return _to_int_or_none(x, name=name)

def load_geometries(
    cht_manifest_json: Optional[Union[str, Path]],
    hspc_manifest_json: Optional[Union[str, Path]],
    large_cht_manifest_json: Optional[Union[str, Path]] = None,
) -> GeometryMeta:
    # --- HSPC: read patch_height (optional) ---
    ph = None
    cfd_small = None
    cutoff_small = None
    if hspc_manifest_json is not None:
        hspc_man = Path(hspc_manifest_json).expanduser().resolve()
        hspc_dict = _read_json(hspc_man)
        ph = hspc_dict.get("patch_height")
        ph = _to_int_or_none(ph, name="patch_height")

    # --- CHT (small): required ---
    if cht_manifest_json is not None:
        cht_man = Path(cht_manifest_json).expanduser().resolve()
        cht_dict = _read_json(cht_man)
        
        if "cht_final_dim" not in cht_dict:
            raise KeyError(f"{cht_man} missing 'cht_final_dim'")
    
        cfd = cht_dict["cht_final_dim"]
        if isinstance(cfd, dict):
            cfd_small = {str(k): int(v) for k, v in cfd.items()}
        else:
            cfd_small = int(cfd)
    
        cutoff_small = _parse_cutoff(cht_dict.get("cutoff"), name="cutoff")

    # if no large model return early
    if large_cht_manifest_json is None:
        return GeometryMeta(
            patch_height=ph,
            cht_final_dim=cfd_small,
            cutoff=cutoff_small,
        )

    large_cht_man = Path(large_cht_manifest_json).expanduser().resolve()
    large_cht_dict = _read_json(large_cht_man)

    if "cht_final_dim" not in large_cht_dict:
        raise KeyError(f"{large_cht_man} missing 'cht_final_dim'")

    cfd_l = large_cht_dict["cht_final_dim"]
    if isinstance(cfd_l, dict):
        cfd_large = {str(k): int(v) for k, v in cfd_l.items()}
    else:
        cfd_large = int(cfd_l)

    cutoff_large = _parse_cutoff(large_cht_dict.get("cutoff"), name="cutoff_l")
    if cutoff_large is None:
        raise KeyError(f"{large_cht_man} missing 'cutoff'")

    # When have a large model: cutoffs must be ints (not tuples)
    if not isinstance(cutoff_small, int):
        raise TypeError(
            f"small cutoff must be a single int when large model exists, got {cutoff_small!r}"
        )
    if not isinstance(cutoff_large, int):
        raise TypeError(
            f"large cutoff must be a single int when large model exists, got {cutoff_large!r}"
        )

    return GeometryMeta(
        patch_height=ph,
        cht_final_dim={"small": cfd_small, "large": cfd_large},
        cutoff=(int(cutoff_small), int(cutoff_large)),
    )

def load_model(
    *,
    manifest_path: Optional[Union[str, Path]] = None,  # bundle/training json
    model_path: Optional[Union[str, Path]] = None,     # flat "best_*.json"
    kind: ModelKind,
    name: str,
    model_root: Union[str, Path],
    hf_id: str,
    hf_repo: str,
    ) -> ModelMeta:
      

    if kind not in ("cht", "hspc"):
        raise ValueError(f"kind must be 'cht' or 'hspc', got {kind!r}")

    bundle_section_for_name = {
        "cht_model": "cht_model",
        "cht_model_between": "cht_model",  # b/c typically smaller model of given run
        "cht_model_large": "cht_model_large",
        "hspc_model": "hspc_model",
    }
    if name not in bundle_section_for_name:
        raise ValueError(f"Unknown name {name!r}. Expected one of {list(bundle_section_for_name)}")

    if manifest_path is None and model_path is None:
        return ModelMeta(
            kind=kind,
            checkpoint_path=None,
            architecture=None,
            aug_type=None,
            rgb_to_grey=None,
            cellprob_threshold=None,
            train_dim=None,
            patch_height=None,
            med_cell_area=None,
            ninety_five_perc_area=None,
            extra={"name": name, "disabled": True},
        )

    # decide source
    if model_path is not None:
        src_path = Path(model_path).expanduser().resolve()
        base = src_path.parent
        local_dict = _read_json(src_path)
    else:
        src_path = Path(manifest_path).expanduser().resolve()
        base = src_path.parent
        b = _read_json(src_path)
        section_key = bundle_section_for_name[name]
        if section_key not in b:
            raise KeyError(f"{src_path} missing section {section_key!r}")
        local_dict = b[section_key]

        # pull top-level stats if present
        local_dict = dict(local_dict)  # copy
        for k in ("patch_height", "med_cell_area", "ninety_five_perc_area"):
            if k not in local_dict and k in b:
                local_dict[k] = b.get(k)

    # required keys
    req = ["aug_type", "rgb_to_grey", "train_dim"]
    missing = [k for k in req if k not in local_dict or local_dict[k] is None]
    if missing:
        raise KeyError(f"{src_path} missing required keys: {missing}")

    thr = local_dict.get("best_threshold", local_dict.get("cellprob_threshold"))
    if thr is None:
        raise KeyError(f"{src_path} missing best_threshold or cellprob_threshold")

    ckpt_path=local_dict.get("best_model_path", local_dict.get("checkpoint_path"))
    if ckpt_path is None:
        raise KeyError(f"{src_path} missing checkpoint_path")
    
    resolve_ckpt_path = get_cached_file(
        model_pth=ckpt_path,
        model_root=model_root,
        hf_id=hf_id,
        hf_repo=hf_repo,
    )  
    
    
    ## from now on model paths will save architecture
    arch = local_dict.get("architecture") or "Unet"

    train_dim = local_dict["train_dim"]
    if isinstance(train_dim, dict):
        train_dim = {str(k): int(v) for k, v in train_dim.items()}
    else:
        train_dim = int(train_dim)

    extra = dict(local_dict.get("extra") or {})
    known = set(req) | {
        "best_threshold", "cellprob_threshold",
        "architecture",
        "patch_height", "med_cell_area", "ninety_five_perc_area",
        "extra"
    }
    for k, v in local_dict.items():
        if k not in known:
            extra.setdefault(k, v)
    
    return ModelMeta(
        kind=kind,
        checkpoint_path=resolve_ckpt_path,
        architecture=str(arch),
        aug_type=str(local_dict["aug_type"]),
        rgb_to_grey=str(local_dict["rgb_to_grey"]),
        cellprob_threshold=float(thr),
        train_dim=train_dim,
        patch_height=(int(local_dict["patch_height"]) if local_dict.get("patch_height") is not None else None),
        med_cell_area=(float(local_dict["med_cell_area"]) if local_dict.get("med_cell_area") is not None else None),
        ninety_five_perc_area=(float(local_dict["ninety_five_perc_area"]) if local_dict.get("ninety_five_perc_area") is not None else None),
        extra=extra,
    )


def load_pipeline_cfg(
    args,
    *,
    KEYENCE_GLOBAL: Optional[dict] = None,
    CS_GLOBAL: Optional[dict] = None,
    COMBINED_GLOBAL: Optional[dict] = None,
    HF_ID: Optional[str] = None,
    HF_REPO: Optional[str] = None,
    MODEL_ROOT: Optional[Union[str, Path]] = None,
) -> PipelineCfg:

    # Pull from module-level globals if not provided
    if KEYENCE_GLOBAL is None:
        KEYENCE_GLOBAL = KEYENCE_GLOBAL_DEFAULT
    if CS_GLOBAL is None:
        CS_GLOBAL = CS_GLOBAL_DEFAULT
    if COMBINED_GLOBAL is None:
        COMBINED_GLOBAL = COMBINED_GLOBAL_DEFAULT
    if HF_ID is None:
        HF_ID = HF_ID_DEFAULT
    if HF_REPO is None:
        HF_REPO = HF_REPO_DEFAULT
    if MODEL_ROOT is None:
        MODEL_ROOT = MODEL_ROOT_DEFAULT
    
    cht_manifest_cache_json=None
    hspc_manifest_cache_json=None
    large_cht_manifest_cache_json=None
    hspc_model_cache_json=None
    
    spec = pipeline_manifest_creator(args, KEYENCE_GLOBAL, CS_GLOBAL, COMBINED_GLOBAL)

    # always read patch_height from HSPC manifest/bundle
    hspc_manifest_json = spec["manifest_hspc"]
    # CHT manifest could be split dict or single
    if isinstance(spec.get("manifest_cht"), dict):
        cht_manifest_json = spec["manifest_cht"]["small"]
        large_cht_manifest_json = spec["manifest_cht"].get("large")
    else:
        cht_manifest_json = spec["manifest_cht"]
        large_cht_manifest_json = None
    
    if cht_manifest_json is not None:
        cht_manifest_cache_json = get_cached_file(model_pth = cht_manifest_json,
                                                  model_root = MODEL_ROOT,
                                                  hf_id = HF_ID,
                                                  hf_repo = HF_REPO)
    if hspc_manifest_json is not None:
        hspc_manifest_cache_json =get_cached_file(model_pth = hspc_manifest_json,
                                                  model_root = MODEL_ROOT,
                                                  hf_id = HF_ID,
                                                  hf_repo = HF_REPO)
                                                  
    if large_cht_manifest_json is not None:
        large_cht_manifest_cache_json = get_cached_file(model_pth = large_cht_manifest_json,
                                                                    model_root = MODEL_ROOT,
                                                                    hf_id = HF_ID,
                                                                    hf_repo = HF_REPO)
    geom = load_geometries(
        cht_manifest_json=cht_manifest_cache_json,
        hspc_manifest_json=hspc_manifest_cache_json,
        large_cht_manifest_json=large_cht_manifest_cache_json,
    )

    if spec.get("model_hspc") is not None:
        hspc_model_cache_json=get_cached_file(model_pth = spec.get("model_hspc"),
                                              model_root = MODEL_ROOT,
                                              hf_id = HF_ID,
                                              hf_repo = HF_REPO)
    # HSPC -- only one model per run
    hspc = load_model(
        kind="hspc",
        name="hspc_model",
        manifest_path=hspc_manifest_cache_json,   # bundle path if model_path=None
        model_path=hspc_model_cache_json,     # flat best json if present
        model_root = MODEL_ROOT, hf_id = HF_ID, hf_repo = HF_REPO
    )
    hspc = override_modelmeta_from_args(hspc, args, name="hspc_model")

    cht_between = None
    cht_large = None
    
    cht_model_cache_json = None 
    if spec.get("model_cht") is not None:
        cht_model_cache_json=get_cached_file(model_pth = spec.get("model_cht"),
                                            model_root = MODEL_ROOT,
                                            hf_id = HF_ID,
                                            hf_repo = HF_REPO)
                                        
    cht = load_model(kind="cht", name="cht_model", manifest_path=cht_manifest_cache_json, model_path=cht_model_cache_json,
                     model_root = MODEL_ROOT, hf_id = HF_ID, hf_repo = HF_REPO)
    cht = override_modelmeta_from_args(cht, args, name="cht_model")
    
    ## safe defaults
    load_btwn = False
    load_large = False
    ## looking to see if need to load in manifest for large variables    
    if cht_manifest_cache_json is not None:
        cht_manifest_dict = _read_json(Path(cht_manifest_cache_json))
        load_btwn = has_usable_cht_large(cht_manifest_dict, "cht_model_between") or (spec.get("model_cht_between") is not None)
        load_large = has_usable_cht_large(cht_manifest_dict, "cht_model_large") or (spec.get("model_cht_large") is not None)

    alt_cht_model_cache_json = cht_manifest_cache_json
    if isinstance(spec["manifest_cht"], dict):
        alt_cht_model_cache_json= get_cached_file(model_pth = spec["manifest_cht"].get("large"),
                                   model_root = MODEL_ROOT, hf_id = HF_ID, hf_repo = HF_REPO)

    if load_btwn:
        cht_between_model_cache=None
        if spec.get("model_cht_between") is not None:
            cht_between_model_cache = get_cached_file(model_pth = spec.get("model_cht_between"),
                                       model_root = MODEL_ROOT, hf_id = HF_ID, hf_repo = HF_REPO)
        cht_between = load_model(kind="cht", name="cht_model_between", 
                                 manifest_path=alt_cht_model_cache_json,
                                 model_path=cht_between_model_cache,
                                 model_root = MODEL_ROOT, hf_id = HF_ID, hf_repo = HF_REPO)
    if load_large:
        cht_large_model_cache=None
        if spec.get("model_cht_large") is not None:
            cht_large_model_cache = get_cached_file(model_pth = spec.get("model_cht_large"),
                                       model_root = MODEL_ROOT, hf_id = HF_ID, hf_repo = HF_REPO)
        cht_large = load_model(kind="cht", name="cht_model_large", 
                                 manifest_path=alt_cht_model_cache_json,
                                 model_path=cht_large_model_cache,
                                 model_root = MODEL_ROOT, hf_id = HF_ID, hf_repo = HF_REPO)
    
    if cht_between is not None:
        cht_between = override_modelmeta_from_args(cht_between, args, name="cht_model_between")
    if cht_large is not None:
        cht_large = override_modelmeta_from_args(cht_large, args, name="cht_model_large")

    is_split = isinstance(spec.get("manifest_cht"), dict)

    return PipelineCfg(
        cht=cht,
        hspc=hspc,
        geometry=geom,
        cht_between=cht_between,
        cht_large=cht_large,
        split_small_dir=("small" if is_split else None),
        split_between_dir=("between" if cht_between else None),
        split_large_dir=("large" if cht_large else None),
    )

from dataclasses import dataclass
from pathlib import Path

@dataclass
class Args:
    img_type: "keyence"
    json_path: Optional[str] = None

def smoke_test_one(img_type: str) -> None:
    args = Args(img_type=img_type)

    cfg = load_pipeline_cfg(
        args,
    )

    print("\n" + "=" * 80)
    print(f"SMOKE TEST img_type={img_type!r}")
    print("- geometry")
    print("  patch_height:", cfg.geometry.patch_height)
    print("  cht_final_dim:", cfg.geometry.cht_final_dim)
    print("  cutoff:", cfg.geometry.cutoff)

    print("- HSPC model")
    print("  ckpt:", cfg.hspc.checkpoint_path)
    print("  thr:", cfg.hspc.cellprob_threshold)
    print("  train_dim:", cfg.hspc.train_dim)

    print("- CHT small model")
    print("  ckpt:", cfg.cht.checkpoint_path)
    print("  thr:", cfg.cht.cellprob_threshold)
    print("  train_dim:", cfg.cht.train_dim)

    print("- optional models")
    print("  cht_between:", "YES" if cfg.cht_between else "NO")
    if cfg.cht_between:
        print("    ckpt:", cfg.cht_between.checkpoint_path)

    print("  cht_large:", "YES" if cfg.cht_large else "NO")
    if cfg.cht_large:
        print("    ckpt:", cfg.cht_large.checkpoint_path)

def smoke_test_keyence_and_cs():
    for t in ("keyence", "chem_screen", "combined"):
        try:
            smoke_test_one(t)
            print("✅ success")
        except Exception as e:
            print("❌ failed:", repr(e))

# run it
if __name__ == "__main__":
    smoke_test_keyence_and_cs()

