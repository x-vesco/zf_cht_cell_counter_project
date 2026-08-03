import argparse
from pathlib import Path
from typing import Optional
from dataclasses import replace
import os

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

def _env_flag(name: str, default: bool = False) -> bool:
    """Return a boolean CLI default from an environment variable."""
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "t", "yes", "y", "on"}

def _env_path(name: str) -> Optional[str]:
    """Return a path-like CLI default from an environment variable."""
    value = os.environ.get(name)
    if value is None:
        return None
    value = value.strip()
    return value or None  
  
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Run a pre-trained model to quantify the number of HSPCs in a given CHT image')
    parser.add_argument('--img_dir', metavar='image_directory', type=str, default=Path.cwd(),
                        help='Image directory: All images in this directory will be evaluated')
    parser.add_argument('--img_type', metavar='image_type', type=str, choices = ["keyence", "chem_screen", "combined", "self_trained"], 
                        default="keyence",
                        help="""Default trained-model family used for BOTH CHT and HSPC unless component-specific overrides are provided:                                "keyence": Runx-mCherry images (640x480) from Blaser lab microscope
                                  - denser HSPCs in CHT region / consistent orientation
                                "chem_screen": Runx-mCherry 1806 × 1753 pixels (+-449 × 454) images from chemical screening laboratory
                                  - much more spaced out with large areas of black space
                                "combined": trained on both of these directories
                                  - best to use if unsure on fit but is less effective at predicting CHT region
                                 "self_trained": provide .json of newly trained models from train_zf_counter
                                  - if planning to using this function, please keep models (_ckpt.pth) and model .json
                                    in same location or change filepaths if moved in main .json""")
    parser.add_argument('--cht_img_type', metavar='cht_image_type', type=str,
                        choices=["keyence", "chem_screen", "combined", "self_trained"], default=None,
                        help='Optional CHT-specific model family override; defaults to --img_type when omitted.')
    parser.add_argument('--hspc_img_type', metavar='hspc_image_type', type=str,
                        choices=["keyence", "chem_screen", "combined", "self_trained"], default=None,
                        help='Optional HSPC-specific model family override; defaults to --img_type when omitted.')    
    parser.add_argument('--specify_images', metavar='image_variable_specification', type=str, default="none", 
                        choices = ["interactive", "config", "none"], 
                        help="""Running mode. Valid values:
                                - interactive: interactive tool in CLI that allows for file exclusion and variable parsing
                                - config: in `img_dir`, need a zf_counter_config.csv with columns (file, run) where file is filename and run is T/F
                                  on running image ***note: no figure creation as right now does not support other variables***
                                      - this config file can be created by first running generate_config.py with --img_dir arg 
                                      - do not use this config choice unless this file has been created 
                                - none: inference will be ran on all images without figure creation      
                                  """)   
    parser.add_argument(
        '--file_config_path',
        type=str,
        default=None,
        help=(
            "Optional path to image selection config (.csv/.tsv/.txt). "
            "Used when --specify_images config; overrides img_dir/zf_counter_config.csv."
        ),
    )
    parser.add_argument('--mode', metavar='mode', type=str, default="full", choices=["full", "tail"],
                        help="""Running mode. Valid values:
                                - tail: outputs just predicted CHT (img_mask.png) for each region                             
                                - full: outputs predicted CHT, and directory with HSPCs imgs, and csv of HSPC counts
                                """)                                  
    parser.add_argument('--inf_dir', metavar='inference_directory', type=str, default=(Path.cwd() / "inference"),
                        help='''Inference directory: All images will be coppied to here, with CHT and HSPC infernence
                              -cell-counts will be found at this directory''')
    parser.add_argument('--roi_dir', metavar='imagej.roi_dir', type=str, default=None,
                        help='''Directory with imageJ .roi for points of comparision if running inter-human agreement analysis without segmented cells\
                                defaults to NoneType''')
    parser.add_argument('--name_of_annotator', type=str, default="Unknown",
                        help='Name of annotator of cell-counter that created .rois')                                
    parser.add_argument('--json_path', type=str, default=None,
                        help='''If --img_type == "self_trained" need to provide full path to train_zebrafish_counter_mm_dd_yyyy.json 
                                      note: please make sure .json and model paths (_ckpt.pth) in this file are current if have been moved''')
    parser.add_argument('--alt_json', type=str, default=None,
                        help='Optional self_trained config JSON using global-style keys (manifest_*, model_*).')
    parser.add_argument('--hspc_manifest_json', type=str, default=None,
                        help='Optional: explicit HSPC manifest JSON for self_trained/advanced runs.')
    parser.add_argument('--cht_manifest_json', type=str, default=None,
                        help='Optional: explicit CHT manifest JSON for self_trained/advanced runs.')
    parser.add_argument('--between_manifest_json', type=str, default=None,
                        help='Optional: explicit CHT-between manifest JSON for split/full-image runs.')
    parser.add_argument('--large_cht_manifest_json', type=str, default=None,
                        help='Optional: explicit large-CHT manifest JSON for split/full-image runs.')
    parser.add_argument('--cutoff_override', type=str, default=None,
                        help='Optional geometry cutoff override. Accepts int (e.g. 900) or two ints (e.g. 700,1200).')
    parser.add_argument('--manifests_json', type=str, default=None,
                        help='Optional reproducible manifest config JSON with keys like hspc/cht/between/large/cutoff(s)/cutoff_manifest_json.')    
    parser.add_argument('--batch_size', type=int, default=1,
                        help='Batch size used for predictions - Larger batch sizes increase speed but need greater GPU availability')
    parser.add_argument(
        '--group_hspc_patches_by_root',
        action='store_true',
        help=(
            'For HSPC segmentation only, keep batches within one root_pXX patch family. '
            'The requested --batch_size is still used within each root.'
        ),
    )    
    parser.add_argument('--source_image_batch_size', type=int, default=None,
                        help='Batch size for source/full-image CHT predictions. Use 1 for single-source-image latency. Defaults to --batch_size.')
    parser.add_argument('--patch_batch_size', type=int, default=None,
                        help='Batch size for within-image or patch-level HSPC predictions. Defaults to --batch_size.')
    parser.add_argument(
        '--benchmark_compute',
        action='store_true',
        help='Record compute timing rows for production run_count U-Net stages.',
    )
    parser.add_argument(
        '--benchmark_name',
        type=str,
        default='run_count_compute_benchmark',
        help='Output basename for --benchmark_compute CSV/JSON written in inf_dir.',
    )
    parser.add_argument(
        '--benchmark_stages',
        type=str,
        choices=['all', 'cht', 'hspc'],
        default='all',
        help=(
            'Limit --benchmark_compute to selected production U-Net stage(s). '
            'Use hspc with an inf_dir that already contains CHT-derived patches to '
            'avoid rerunning cht_patching.py during batch-size probes.'
        ),
    )
    parser.add_argument(
        '--skip_cht_patching',
        action='store_true',
        help=(
            'In --mode full, reuse existing patches/crop_and_rotated outputs in inf_dir '
            'instead of calling cht_patching.py. Intended for HSPC batch-size benchmarking '
            'after preprocessing has already populated inf_dir.'
        ),
    ) 
    parser.add_argument('--cht_nd2_chan', type=str, default="R", choices = ["R", "G", "B", "GREY"], 
                        help='Channel Color ["R" (red), "G" (green), "B" (blue), or GREY] for .nd2 files for CHT tissue reporting transgene')
    parser.add_argument('--hspc_nd2_chan', type=str, default="G", choices = ["R", "G", "B", "GREY"], 
                        help='Channel Color ["R" (red), "G" (green), "B" (blue), or GREY] for .nd2 files for HSPC reporting transgene')
    parser.add_argument('--nd2_rgb_index', metavar='nd2_idx', type=str, default="GR",
                        help=("ND2 channel-to-RGB mapping (R/G/B). String length must equal ND2 channel count. "
                        "Typical 2-channel Nikon: 'GR' means GFP (ch0)→Green and mCherry (ch1)→Red."
                        ))
    parser.add_argument('--write_crop_and_rotated', action='store_true', default=False,
                        help='Write crop_and_rotated intermediate files (default: off).')                        
    parser.add_argument('--auto_rescale_cell_area', type=float, default=None,
                        help='Auto-rescale of patches and CHT region to reflect this provided median cell area')
    parser.add_argument(
        '--threshold_discount',
        type=float,
        default=0.0,
        help='Global fallback discount for CHT/HSPC cellprob thresholds (clipped to [0, 1]).',
    )
    parser.add_argument(
        '--cht_threshold_discount',
        type=float,
        default=None,
        help='Subtract this value from loaded CHT cellprob threshold(s) at inference time (clipped to [0, 1]).',
    )
    parser.add_argument(
        '--hspc_threshold_discount',
        type=float,
        default=None,
        help='Subtract this value from loaded HSPC cellprob threshold(s) at inference time (clipped to [0, 1]).',
    )
    parser.add_argument(
        '--rgb_to_grey_override',
        type=str,
        choices=RGB_TO_GREY_CHOICES,
        default=None,
        help='Override rgb_to_grey for both CHT and HSPC models at inference time.',
    )
    parser.add_argument(
        '--cht_rgb_to_grey_override',
        type=str,
        choices=RGB_TO_GREY_CHOICES,
        default=None,
        help='Override rgb_to_grey only for CHT inference models.',
    )
    parser.add_argument(
        '--hspc_rgb_to_grey_override',
        type=str,
        choices=RGB_TO_GREY_CHOICES,
        default=None,
        help='Override rgb_to_grey only for HSPC inference models.',
    )
    parser.add_argument(
        '--f1_inst_seg_type',
        type=str,
        choices=['fps', 'connected_comp'],
        default='fps',
        help='Instance-seg variant used for HSPC threshold F1 selection when benchmarking stitched outputs.',
    )    
    parser.add_argument(
        '--save_inst_npy',
        action='store_true',
        help='Save per-patch and stitched instance label maps as *_inst.npy (unique non-zero integer cell IDs).',
    )
    parser.add_argument(
        '--compare_inst_seg',
        action='store_true',
        help='In full mode, compare stitched *_inst.npy predictions vs stitched *_seg.npy labels and export agreement CSV.',
    )
    parser.add_argument(
        '--compare_inst_only',
        action='store_true',
        help=(
            'Only rerun the stitched *_inst.npy vs *_seg.npy comparison, then exit. '
            'Use --stitched_dir to point at a specific directory, or defaults to --inf_dir/stitched.'
        ),
    )
    parser.add_argument(
        '--stitched_dir',
        type=str,
        default=None,
        help='Specific stitched directory to use with --compare_inst_only or --compare_inst_seg.',
    )
    parser.add_argument(
        '--stitched_dirs',
        type=str,
        nargs='+',
        default=None,
        help='One or more stitched directories to correct with --compare_inst_only.',
    )
    parser.add_argument(
        '--compare_inst_full_gt_seg_dir',
        type=str,
        default=None,
        help=(
            'Directory containing full-image *_seg.npy GT masks. Counts are read directly from these masks '
            'and missing full-image GT objects are added as FNs.'
        ),
    )
    parser.add_argument(
        '--compare_inst_full_gt_seg_suffix',
        type=str,
        default='_seg.npy',
        help='Suffix for full-image GT mask files in --compare_inst_full_gt_seg_dir.',
    )
    parser.add_argument(
        '--compare_inst_full_gt_recursive',
        action='store_true',
        help='Search recursively under --compare_inst_full_gt_seg_dir for full-image GT seg masks.',
    )
    parser.add_argument(
        '--compare_inst_debug',
        action='store_true',
        default=_env_flag("ZF_COMPARE_INST_DEBUG"),
        help=(
            'Print detailed root matching/count diagnostics for compare-only/full-GT corrections. '
            'Can also be enabled with ZF_COMPARE_INST_DEBUG=1.'
        ),
    )
    parser.add_argument(
        '--compare_inst_count_csv',
        type=str,
        default=None,
        help=(
            'Optional full/original image count CSV used to correct missing objects outside the stitched crop.'
        ),
    )
    parser.add_argument(
        '--compare_inst_count_root_col',
        type=str,
        default=None,
        help='Root/file column in --compare_inst_count_csv; inferred from common names when omitted.',
    )
    parser.add_argument(
        '--compare_inst_count_col',
        type=str,
        default=None,
        help='Count column in --compare_inst_count_csv; inferred from common names when omitted.',
    )
    parser.add_argument(
        '--compare_inst_count_correction_target',
        type=str,
        choices=['first_fp', 'first_fn', 'second_fp', 'second_fn', 'none'],
        default='first_fp',
        help=(
            'How to apply external count deltas: *_fp adds missing counts as FPs; '
            '*_fn adds missing counts as FNs; first/second selects which compared file count is corrected.'
        ),
    )
    parser.add_argument(
        '--save_inst_overlap',
        action='store_true',
        help='When --compare_inst_seg is enabled, also save TP/FP/FN overlap PNGs in stitched/overlap.',
    )    
    parser.add_argument(
        '--keep_existing_cht_masks',
        action='store_true',
        help='Do not delete existing *_mask.png / *_mask.npy files in inf_dir before CHT inference.',
    )
    parser.add_argument(
        '--patch_output_mode',
        type=str,
        choices=["png", "npy"],
        default="png",
        help='Patch file output format used during CHT->HSPC preprocessing.',
    )
    parser.add_argument(
        '--cht_preprocessing_backend',
        type=str,
        choices=["legacy", "cv2_roi_local"],
        default="legacy",
        help=(
            'CHT crop/rotate/patch preprocessing backend. legacy uses the original '
            'scikit-image full-image rotation path; cv2_roi_local uses the OpenCV '
            'ROI-local affine path from cht_roi_local.py.'
        ),
    )    
    parser.add_argument(
        '--no_patch_write_files',
        action='store_false',
        dest='patch_write_files',
        help='Do not write patch artifacts to disk.',
    )
    parser.add_argument(
        '--cht_gpu_mode',
        type=str,
        choices=["auto", "cpu", "gpu"],
        default="auto",
        help='GPU usage mode for CHT full-image preprocessing.',
    )
    parser.add_argument(
        '--cht_worker_count',
        type=str,
        default="1",
        help=(
            'Worker count for per-image CHT localization/rotation preprocessing. '
            'Use 1 for serial execution, an integer for CPU worker-pool execution, '
            'or auto to use a small CPU pool while keeping explicit GPU mode serial.'
        ),
    )    
    parser.add_argument(
        '--crop_rot_bbox_svg_dir',
        type=str,
        default=_env_path("ZF_CROP_ROT_BBOX_SVG_DIR"),
        help=(
            'Optional directory for crop/rotated bounding-box SVG visualizations. '
            'Can also be set with ZF_CROP_ROT_BBOX_SVG_DIR.'
        ),
    )
    parser.add_argument(
        '--cht_bbox_svg_dir',
        type=str,
        default=_env_path("ZF_CHT_BBOX_SVG_DIR"),
        help=(
            'Optional directory for CHT bounding-box SVG visualizations. '
            'Can also be set with ZF_CHT_BBOX_SVG_DIR.'
        ),
    )
    parser.add_argument(
        '--patch_bbox_svg_dir',
        type=str,
        default=_env_path("ZF_PATCH_BBOX_SVG_DIR"),
        help=(
            'Optional directory for patch bounding-box SVG visualizations. '
            'Can also be set with ZF_PATCH_BBOX_SVG_DIR.'
        ),
    )    
    parser.add_argument(
        '--patch_label_viz_dir',
        type=str,
        default=_env_path("ZF_PATCH_LABEL_VIZ_DIR"),
        help=(
            'Optional directory for patch label panel visualizations. '
            'Can also be set with ZF_PATCH_LABEL_VIZ_DIR.'
        ),
    )
    parser.add_argument(
        '--label_color_viz_dir',
        type=str,
        default=_env_path("ZF_LABEL_COLOR_VIZ_DIR"),
        help=(
            'Optional directory for colorized label-map visualizations. '
            'Can also be set with ZF_LABEL_COLOR_VIZ_DIR.'
        ),
    )
    parser.add_argument(
        '--label_bw_viz_dir',
        type=str,
        default=_env_path("ZF_LABEL_BW_VIZ_DIR"),
        help=(
            'Optional directory for black-and-white label-map visualizations. '
            'Can also be set with ZF_LABEL_BW_VIZ_DIR.'
        ),
    )
    parser.add_argument(
        '--rgb_border_viz_dir',
        type=str,
        default=_env_path("ZF_RGB_BORDER_VIZ_DIR"),
        help=(
            'Optional directory for RGB border overlay visualizations. '
            'Can also be set with ZF_RGB_BORDER_VIZ_DIR.'
        ),
    )    
    return parser

  ## the actual compiled commands
def cli(args: argparse.Namespace) -> int:
    ## loading in all functions to complete pipeline
    from datetime import datetime
    from pathlib import Path

    from zf_cht_cell_counter.config.runtime import compute_runtime_adjustments, build_patches_for_splits
    from zf_cht_cell_counter.eval.annotator_agreement import compute_annot_agreement_hungarian
    from zf_cht_cell_counter.pipelines.inference_pipeline import (
        resolve_image_selection,
        run_cht_inference_cfg,
        run_hspc_splits,
        finalize_and_export_cellcounts,
        compare_inst_seg_in_stitched,
        clear_existing_cht_masks,
    )
    from zf_cht_cell_counter.config.model_setup import load_pipeline_cfg
    from zf_cht_cell_counter.utils.file_io import _collect_model_input_paths
    from zf_cht_cell_counter.utils.measure_compute import (
        InferenceBenchmarkConfig,
        benchmark_inference_callable,
        write_benchmark_table,
    )
    
    img_dir = Path(args.img_dir).expanduser().resolve()
    ## where images will be moved and then model ran 
    ## do not want to overwrite original images
    inf_dir = Path(args.inf_dir).expanduser().resolve()
    inf_dir.mkdir(parents=True, exist_ok=True)

    if args.compare_inst_seg and not args.save_inst_npy and not args.compare_inst_only:
        raise ValueError("--compare_inst_seg requires --save_inst_npy so stitched *_inst.npy files exist.")

    if args.compare_inst_only:
        stitched_dirs = args.stitched_dirs or ([args.stitched_dir] if args.stitched_dir else [inf_dir / "stitched"])
        for stitched_dir in stitched_dirs:
            compare_inst_seg_in_stitched(
                stitched_dir=Path(stitched_dir).expanduser().resolve(),
                img_type=str(args.img_type),
                threshold=float(0.50),
                save_overlap_img=bool(args.save_inst_overlap),
                external_counts_csv=args.compare_inst_count_csv,
                external_count_root_col=args.compare_inst_count_root_col,
                external_count_col=args.compare_inst_count_col,
                count_correction_target=args.compare_inst_count_correction_target,
                full_gt_seg_dir=args.compare_inst_full_gt_seg_dir,
                full_gt_seg_suffix=args.compare_inst_full_gt_seg_suffix,
                full_gt_recursive=bool(args.compare_inst_full_gt_recursive),
                debug=bool(args.compare_inst_debug),                
            )
        return 0
      
    ## root directory where models are kept locally in lab
    model_root = Path('/workspace/ai_imaging_models/models')

    date_mm_dd_yyyy = datetime.now().strftime("%m_%d_%Y")

    cfg = load_pipeline_cfg(args)
    
    shared_rgb_override = args.rgb_to_grey_override
    cht_rgb_override = args.cht_rgb_to_grey_override or shared_rgb_override
    hspc_rgb_override = args.hspc_rgb_to_grey_override or shared_rgb_override

    if cht_rgb_override is not None or hspc_rgb_override is not None:
        cfg = replace(
            cfg,
            cht=replace(cfg.cht, rgb_to_grey=cht_rgb_override or cfg.cht.rgb_to_grey),
            hspc=replace(cfg.hspc, rgb_to_grey=hspc_rgb_override or cfg.hspc.rgb_to_grey),
            cht_between=(
                replace(cfg.cht_between, rgb_to_grey=cht_rgb_override or cfg.cht_between.rgb_to_grey)
                if cfg.cht_between is not None else None
            ),
            cht_large=(
                replace(cfg.cht_large, rgb_to_grey=cht_rgb_override or cfg.cht_large.rgb_to_grey)
                if cfg.cht_large is not None else None
            ),
        )

    threshold_discount = float(args.threshold_discount or 0.0)
    cht_threshold_discount = (
        float(args.cht_threshold_discount)
        if args.cht_threshold_discount is not None else threshold_discount
    )
    hspc_threshold_discount = (
        float(args.hspc_threshold_discount)
        if args.hspc_threshold_discount is not None else threshold_discount
    )
    if cht_threshold_discount != 0.0 or hspc_threshold_discount != 0.0:
        def _discount_threshold(thr: float | None, discount: float) -> float | None:
            if thr is None:
                return None
            return max(0.0, min(1.0, float(thr) - discount))

        cfg = replace(
            cfg,
            cht=replace(
                cfg.cht,
                cellprob_threshold=_discount_threshold(cfg.cht.cellprob_threshold, cht_threshold_discount),
            ),
            hspc=replace(
                cfg.hspc,
                cellprob_threshold=_discount_threshold(cfg.hspc.cellprob_threshold, hspc_threshold_discount),
            ),
            cht_between=(
                replace(
                    cfg.cht_between,
                    cellprob_threshold=_discount_threshold(
                        cfg.cht_between.cellprob_threshold,
                        cht_threshold_discount,
                    ),
                )
                if cfg.cht_between is not None else None
            ),
            cht_large=(
                replace(
                    cfg.cht_large,
                    cellprob_threshold=_discount_threshold(
                        cfg.cht_large.cellprob_threshold,
                        cht_threshold_discount,
                    ),
                )
                if cfg.cht_large is not None else None
            ),
        )

    args.source_image_batch_size = int(args.source_image_batch_size or args.batch_size)
    args.patch_batch_size = int(args.patch_batch_size or args.batch_size)
    
    benchmark_stage = getattr(args, 'benchmark_stages', 'all')
    run_cht_stage = benchmark_stage in {'all', 'cht'}
    run_hspc_stage = benchmark_stage in {'all', 'hspc'}
    
    tf_dict, parse_var_df, tf_df, config_df = resolve_image_selection(args, img_dir, inf_dir)
    if run_cht_stage and not args.keep_existing_cht_masks:
        removed_masks = clear_existing_cht_masks(inf_dir)
        if removed_masks > 0:
            print(f"Removed {removed_masks} existing *_mask.png/*_mask.npy files before CHT inference.")
        remaining_masks = list(inf_dir.glob("*_mask.png")) + list(inf_dir.glob("*_mask.npy"))
        if remaining_masks:
            raise AssertionError(
                f"Expected no *_mask.png/*_mask.npy before CHT inference, found {len(remaining_masks)} in {inf_dir}."            
                )
    
    rt = compute_runtime_adjustments(args=args, inf_dir=inf_dir, cfg=cfg)
    benchmark_rows = []
    benchmark_cfg = InferenceBenchmarkConfig(warmup_runs=0, repeat_runs=1)
    
    # run CHT segmentation
    input_count = len(_collect_model_input_paths(inf_dir))
    if run_cht_stage and args.benchmark_compute:
        row, _ = benchmark_inference_callable(
            run_fn=lambda: run_cht_inference_cfg(args=args, inf_dir=inf_dir, cfg=cfg, rt=rt),
            strategy='u-net',
            stage='cht_segmentation',
            input_scope='full_img',
            n_inputs=input_count,
            batch_size=int(args.source_image_batch_size),
            config=benchmark_cfg,
            notes='Production run_count CHT U-Net source-image pass; source_image_batch_size recorded. Use source_image_batch_size=1 for single-image latency.'
            )
        benchmark_rows.append(row
        )
    elif run_cht_stage:
        run_cht_inference_cfg(args=args, inf_dir=inf_dir, cfg=cfg, rt=rt)
    else:
        print('Skipping CHT segmentation because --benchmark_stages=hspc was requested.')
        
    if args.mode == "full":
        if getattr(args, 'skip_cht_patching', False) or (args.benchmark_compute and benchmark_stage == 'hspc'):
            print('Skipping CHT crop/rotate/patch preprocessing; reusing existing patches in inf_dir.')
        elif args.benchmark_compute:            
            row, rt = benchmark_inference_callable(
                run_fn=lambda: build_patches_for_splits(args=args, inf_dir=inf_dir, cfg=cfg, rt=rt),
                strategy='u-net',
                stage='cht_crop_rotate_patch',
                input_scope='cht_crop',
                n_inputs=input_count,
                batch_size=None,
                config=benchmark_cfg,
                notes='CHT crop, rotation, and patch extraction from cht_patching.py.',
            )
            benchmark_rows.append(row)
        else:
            rt = build_patches_for_splits(args=args, inf_dir=inf_dir, cfg=cfg, rt=rt)
        roi_df = rt.get("roi_meta_df")
        patch_dirs = [p for p in inf_dir.rglob('patches') if p.is_dir()]
        patch_count = sum(len(_collect_model_input_paths(p)) for p in patch_dirs)

        if not run_hspc_stage:
            combined_df = None
            print('Skipping HSPC segmentation because --benchmark_stages=cht was requested.')
        elif args.benchmark_compute:
            row, combined_df = benchmark_inference_callable(
                run_fn=lambda: run_hspc_splits(args=args, inf_dir=inf_dir, cfg=cfg, rt=rt, roi_meta_df=roi_df),
                strategy='u-net',
                stage='hspc_segmentation',
                input_scope='patch',
                n_inputs=patch_count,
                batch_size=int(args.patch_batch_size),
                config=benchmark_cfg,
                notes='Production run_count HSPC U-Net pass over CHT-derived patches; patch_batch_size recorded separately from source-image batching.',
                )
            benchmark_rows.append(row)
        else:
            combined_df = run_hspc_splits(args=args, inf_dir=inf_dir, cfg=cfg, rt=rt, roi_meta_df=roi_df)
        
        if combined_df is not None:
            combined_df, exp_var = finalize_and_export_cellcounts(
                combined_df=combined_df,
                inf_dir=inf_dir,
                date_mm_dd_yyyy=date_mm_dd_yyyy,
                img_dir=img_dir,
                specify_images=args.specify_images,
                parse_var_df=parse_var_df,
                tf_df=tf_df,
                config_df=config_df,
            )
    
        if args.roi_dir is not None:
            roi_dir = Path(args.roi_dir).expanduser().resolve()
            assert roi_dir.exists(), f".roi dir provided but not found: {roi_dir}"
    
            compute_annot_agreement_hungarian(
                roi_dir=str(roi_dir),
                root_dir=str(inf_dir / "stitched"),
                simp_npy=False,
                name_of_annotator=args.name_of_annotator,
                print_overlap_img=True,
                min_pos_dis=3,
                med_cell_area = rt["adj_med_cell_area"], 
                ninety_five_perc_area = rt["adj_p95_cell_area"],
                rgb_to_grey = cfg.hspc.rgb_to_grey,
                aug_type = cfg.hspc.aug_type,
                cht_rot_df=roi_df,
                ground_truth="roi_dir",
                save_dir="root_dir"
            )

        if args.compare_inst_seg:
            compare_inst_seg_in_stitched(
                stitched_dir=inf_dir / "stitched",
                img_type=str(args.img_type),
                threshold=float(0.50), ## evaluated at this threshold
                save_overlap_img=bool(args.save_inst_overlap),
                external_counts_csv=args.compare_inst_count_csv,
                external_count_root_col=args.compare_inst_count_root_col,
                external_count_col=args.compare_inst_count_col,
                count_correction_target=args.compare_inst_count_correction_target,
                full_gt_seg_dir=args.compare_inst_full_gt_seg_dir,
                full_gt_seg_suffix=args.compare_inst_full_gt_seg_suffix,
                full_gt_recursive=bool(args.compare_inst_full_gt_recursive),
                debug=bool(args.compare_inst_debug),                
            )

    if args.benchmark_compute and benchmark_rows:
        base = inf_dir / str(args.benchmark_name)
        csv_path, json_path = write_benchmark_table(
            benchmark_rows,
            out_csv=base.with_suffix('.csv'),
            out_json=base.with_suffix('.json'),
        )
        print(f"Wrote compute benchmark table: {csv_path}")
        if json_path is not None:
            print(f"Wrote compute benchmark JSON: {json_path}")
            
    return 0 ## ensures ran               
          
def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return cli(args)

### supports both main function and and python - .py running 
if __name__ == "__main__":
    raise SystemExit(main())
