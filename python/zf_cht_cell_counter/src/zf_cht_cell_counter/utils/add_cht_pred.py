def delete_mask_pngs(directory: Union[str, Path], recursive: bool = False) -> int:
    directory = Path(directory).expanduser().resolve()

    if not directory.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory}")

    pattern = "**/*_mask.png" if recursive else "*_mask.png"
    files = list(directory.glob(pattern))

    for f in files:
        f.unlink()

    return len(files)
  

def _load_cht_model_meta(model_json: Union[str, Path]) -> dict:
    """
    Load CHT inference metadata from a model json.
    Supports both training-manifest sections and flat best-model jsons.
    """
    model_json = Path(model_json).expanduser().resolve()
    if not model_json.exists():
        raise FileNotFoundError(f"Model json not found: {model_json}")

    with open(model_json, "r") as f:
        blob = json.load(f)

    # manifest json case
    if isinstance(blob, dict) and "cht_model" in blob and isinstance(blob["cht_model"], dict):
        meta = blob["cht_model"].copy()
    else:
        meta = dict(blob)

    ckpt = meta.get("best_model_path", meta.get("checkpoint_path"))
    if ckpt is None:
        raise KeyError(f"{model_json} missing 'best_model_path'/'checkpoint_path'")

    cellprob = meta.get("best_threshold", meta.get("cellprob_threshold", 0.5))
    train_dim = meta.get("train_dim", None)

    return {
        "checkpoint_path": str(Path(ckpt).expanduser().resolve()),
        "aug_type": str(meta.get("aug_type", "original")),
        "rgb_to_grey": str(meta.get("rgb_to_grey", "stdgreyconv")),
        "architecture": str(meta.get("architecture", "Unet")),
        "cellprob_threshold": float(cellprob),
        "train_dim": (int(train_dim) if train_dim is not None and not isinstance(train_dim, dict) else train_dim),
    }

def predict_cht_and_recompute_validation(
    pred_dir: Union[str, Path],
    pred_type: Literal['patch', 'full_img'] = 'patch',  
    keyence_model_json: Union[str, Path],
    chem_screen_model_json: Union[str, Path],
    large_chem_screen_model_json: Optional[Union[str, Path]] = None,
    crop_rot_dir: Optional[Union[str, Path]] = None,
    geom_json: Optional[Union[str, Path]] = None,
    cutoff: Union[int, Tuple[int, int]] = (900, 1400),
    cht_final_dim: Union[int, tuple] = 1024,
    target_dir: Optional[Union[str, Path]] = None,
    batch_size: int = 8,
    med_cell_area: float = 9.0,
    ninety_five_perc_area: float = 18.0,
    cellprob_thresholds: Optional[List[float]] = None,
    ext_interest: str = "_inst.npy",
) -> str:
    """
    Re-run CHT segmentation on a validation image folder, then stitch patch predictions
    into full-image validation metrics.
    """
    pred_dir = Path(pred_dir).expanduser().resolve()
    patch_dir = Path(patch_dir).expanduser().resolve()
    if target_dir is None:
    target_dir = Path(target_dir).expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
  
    if crop_rot_dir is not None:
        crop_rot_dir = Path(crop_rot_dir).expanduser().resolve()
    else:
        assert pred_type != "patch", "Must define crop_rot_dir if pred_type == 'patch'"
        
    key_meta = _load_cht_model_meta(keyence_model_json)
    chem_meta = _load_cht_model_meta(chem_screen_model_json)
    large_meta = _load_cht_model_meta(large_chem_screen_model_json) if large_chem_screen_model_json is not None else None

    n_deleted = delete_mask_pngs(pred_dir)
    print(f"Deleted {n_deleted} _mask.png so only new preds")
    
    if large_meta is None:
        run_split_cht_unet(
            root_dir=str(pred_dir),
            small_model_path=key_meta["checkpoint_path"],
            large_model_path=chem_meta["checkpoint_path"],
            cutoff=cutoff if isinstance(cutoff, int) else int(cutoff[0]),
            small_model_rgb_to_grey=key_meta["rgb_to_grey"],
            large_model_rgb_to_grey=chem_meta["rgb_to_grey"],
            small_model_aug_type=key_meta["aug_type"],
            large_model_aug_type=chem_meta["aug_type"],
            batch_size=batch_size,
            small_implementation=key_meta["architecture"],
            large_implementation=chem_meta["architecture"],
            small_cellprob_threshold=key_meta["cellprob_threshold"],
            large_cellprob_threshold=chem_meta["cellprob_threshold"],
            small_post_proc_rescale=key_meta["train_dim"],
            large_post_proc_rescale=chem_meta["train_dim"],
        )
    else:
        if not (isinstance(cutoff, tuple) and len(cutoff) == 2):
            raise ValueError("For three CHT models, cutoff must be a tuple: (small_cutoff, large_cutoff)")
        run_split_cht_unet(
            root_dir=str(pred_dir),
            small_model_path=key_meta["checkpoint_path"],
            large_model_path=large_meta["checkpoint_path"],
            between_model_path=chem_meta["checkpoint_path"],
            cutoff=(int(cutoff[0]), int(cutoff[1])),
            small_model_rgb_to_grey=key_meta["rgb_to_grey"],
            large_model_rgb_to_grey=large_meta["rgb_to_grey"],
            between_model_rgb_to_grey=chem_meta["rgb_to_grey"],
            small_model_aug_type=key_meta["aug_type"],
            large_model_aug_type=large_meta["aug_type"],
            between_model_aug_type=chem_meta["aug_type"],
            batch_size=batch_size,
            small_implementation=key_meta["architecture"],
            large_implementation=large_meta["architecture"],
            between_implementation=chem_meta["architecture"],
            small_cellprob_threshold=key_meta["cellprob_threshold"],
            large_cellprob_threshold=large_meta["cellprob_threshold"],
            between_cellprob_threshold=chem_meta["cellprob_threshold"],
            small_post_proc_rescale=key_meta["train_dim"],
            between_post_proc_rescale=chem_meta["train_dim"],
            large_post_proc_rescale=large_meta["train_dim"],
        )

    if cellprob_thresholds is None:
        cellprob_thresholds = [0.5]

    out_csv = assemble_probs_per_dir(
        image_dir=str(image_dir),
        patch_dir=str(patch_dir),
        cht_final_dim=cht_final_dim,
        target_dir=str(target_dir),
        validation=True,
        cellprob_thresholds=cellprob_thresholds,
        med_cell_area=med_cell_area,
        ninety_five_perc_area=ninety_five_perc_area,
        ext_interest=ext_interest,
        cutoff=cutoff,
    )
    return out_csv
