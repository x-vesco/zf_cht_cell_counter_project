import os
import sys
import itertools
import numpy as np
import pandas as pd
import torch
from datetime import datetime
from typing import Optional, Tuple
from pathlib import Path

from cellpose import dynamics

# For computing the flows
from skimage.measure import regionprops
from scipy.ndimage import distance_transform_edt
import torch.nn.functional as F

# Our directory
benchmark_comp_dir = (
    Path(__file__).resolve().parents[1] / "benchmark_comp"
)
sys.path.insert(0, str(benchmark_comp_dir))

from benchmark_utils import (
    find_diameter_aware_scale_factor,
    resize_instance_mask_to_hw,
    target_hw_from_params,
)

from zf_cht_cell_counter.postproc.segment import (
    segment_cells_watershed_from_probs_rel
)
from zf_cht_cell_counter.eval.metrics import average_precision
from zf_cht_cell_counter.training.weight_adj_area import (
    calc_med_cell_p95
)
from zf_cht_cell_counter.utils.image_io import (
    path_to_np_rgbconv,
    _load_seg_mask,
)
from zf_cht_cell_counter.utils.file_io import (
    _collect_model_input_paths
)


def run_loop(
    root_dir: str,
    output_dir: str,
    grid: dict,
    img_type: str,
    save_name: str,
    nd2_rgb_index: Optional[str] = None,
    hspc_nd2_chan: Optional[str] = None,
    goal_diameter: Optional[float] = None,
    scale_factor: Optional[float] = None,
):
    """Run instance-segmentation comparisons.

    If goal_diameter is provided, the scale factor is estimated from the
    directory's *_seg.npy masks. The same spatial scale is applied to labels,
    reconstructed masks, and raw images before computing the metrics.
    """

    # Month-day-year string
    mdy = datetime.now().strftime("%m%d%y")

    grandparent_dir = os.path.basename(
        os.path.dirname(os.path.dirname(root_dir))
    )

    os.makedirs(output_dir, exist_ok=True)

    scale_suffix = (
        f"_goaldiam{float(goal_diameter):g}"
        if goal_diameter is not None
        else ""
    )

    scale_suffix = (
        f"_scale{float(scale_factor):g}"
        if scale_factor is not None
        else scale_suffix
    )

    output_file = (
        f"{save_name}{scale_suffix}_comp_inst_seg_"
        f"{grandparent_dir}_{mdy}.csv"
    )

    output_csv = os.path.join(
        output_dir,
        output_file,
    )

    img_paths = _collect_model_input_paths(root_dir)

    root_names = [
        Path(path).stem
        for path in img_paths
    ]

    all_files = os.listdir(root_dir)

    files_by_lower = {
        file.lower(): file
        for file in all_files
    }

    if (
        goal_diameter is not None
        and scale_factor is not None
    ):
        raise ValueError(
            "Only one of goal_diameter or scale_factor can be provided."
        )

    if goal_diameter is not None:
        scale_factor, _, _ = (
            find_diameter_aware_scale_factor(
                input_dir=root_dir,
                goal_diameter=goal_diameter,
            )
        )

        print(
            f"Rescaling {img_type} to "
            f"goal_diameter={goal_diameter} px "
            f"with scale_factor={scale_factor:.4f}"
        )

    elif scale_factor is not None:
        scale_factor = float(scale_factor)

        print(
            f"Rescaling {img_type} with explicit "
            f"scale_factor={scale_factor:.4f}"
        )

    def target_hw_for(
        hw: Tuple[int, int],
    ) -> Optional[Tuple[int, int]]:
        return target_hw_from_params(
            hw,
            scale_factor=scale_factor,
        )

    def resize_float_image_to_hw(
        img_np: np.ndarray,
        hw: Optional[Tuple[int, int]],
    ) -> np.ndarray:
        if hw is None:
            return img_np

        img = np.asarray(img_np)
        dtype = img.dtype

        if img.ndim == 2:
            img_t = (
                torch.from_numpy(
                    np.ascontiguousarray(img)
                )
                .unsqueeze(0)
                .unsqueeze(0)
                .to(torch.float32)
            )

            out = F.interpolate(
                img_t,
                size=hw,
                mode="bilinear",
                align_corners=False,
            )

            return (
                out.squeeze(0)
                .squeeze(0)
                .cpu()
                .numpy()
                .astype(dtype, copy=False)
            )

        if img.ndim != 3:
            raise ValueError(
                f"Expected 2D or 3D image array, got {img.shape}"
            )

        channels_first = (
            img.shape[0] in (1, 3, 4)
            and img.shape[-1] not in (1, 3, 4)
        )

        if channels_first:
            chw = img
        else:
            chw = np.transpose(
                img,
                (2, 0, 1),
            )

        img_t = (
            torch.from_numpy(
                np.ascontiguousarray(chw)
            )
            .unsqueeze(0)
            .to(torch.float32)
        )

        out = (
            F.interpolate(
                img_t,
                size=hw,
                mode="bilinear",
                align_corners=False,
            )
            .squeeze(0)
            .cpu()
            .numpy()
        )

        if channels_first:
            return out.astype(
                dtype,
                copy=False,
            )

        return (
            np.transpose(
                out,
                (1, 2, 0),
            )
            .astype(
                dtype,
                copy=False,
            )
        )

    def binary_mask_to_2d_flow(
        seg_np_masks: np.ndarray,
        pad: int = 5,
    ) -> np.ndarray:
        """Convert a 2D instance mask into normalized x/y flows."""

        height, width = seg_np_masks.shape

        grad_xy = np.zeros(
            (2, height, width),
            dtype=np.float32,
        )

        props = regionprops(seg_np_masks)

        for prop in props:
            label_number = prop.label

            minr, minc, maxr, maxc = prop.bbox

            mask_roi = (
                seg_np_masks[
                    minr:maxr,
                    minc:maxc,
                ]
                == label_number
            ).astype(np.uint8)

            if mask_roi.sum() == 0:
                continue

            mask_pad = np.pad(
                mask_roi,
                pad,
                mode="constant",
            )

            # Euclidean distance transform inside the object
            distance = distance_transform_edt(mask_pad)

            grad_y, grad_x = np.gradient(distance)

            # Remove the padding
            grad_y = grad_y[
                pad:-pad,
                pad:-pad,
            ]

            grad_x = grad_x[
                pad:-pad,
                pad:-pad,
            ]

            # Zero the flow outside the instance
            grad_y *= mask_roi
            grad_x *= mask_roi

            magnitude = np.sqrt(
                grad_x * grad_x
                + grad_y * grad_y
            )

            denominator = np.maximum(
                magnitude.max(),
                1e-8,
            )

            grad_y /= denominator
            grad_x /= denominator

            grad_xy[
                0,
                minr:maxr,
                minc:maxc,
            ] += grad_y

            grad_xy[
                1,
                minr:maxr,
                minc:maxc,
            ] += grad_x

        return grad_xy

    def to_scalar_float(value):
        array = np.asarray(value)

        if array.size == 1:
            return float(array.item())

        return float(array)

    def resolve_existing_image_path(
        root_name: str,
    ) -> Optional[str]:
        for extension in (
            ".png",
            ".tif",
            ".tiff",
            ".nd2",
        ):
            target = f"{root_name}{extension}"

            exact_path = os.path.join(
                root_dir,
                target,
            )

            if os.path.exists(exact_path):
                return exact_path

            match = files_by_lower.get(
                target.lower()
            )

            if match is not None:
                return os.path.join(
                    root_dir,
                    match,
                )

        return None

    def build_caches(
        root_names,
        root_dir,
        rgb_to_grey_list,
        aug_type_list,
    ):
        seg_cache = {}
        y_probs_cache = {}
        recop_mask_cache = {}
        img_cache = {}
        img_path_cache = {}

        for root_name in root_names:
            img_path = resolve_existing_image_path(
                root_name
            )

            if img_path is None:
                continue

            seg_path = os.path.join(
                root_dir,
                f"{root_name}_seg.npy",
            )

            if not os.path.exists(seg_path):
                continue

            seg = _load_seg_mask(seg_path)

            scaled_hw = target_hw_for(
                seg.shape
            )

            if scaled_hw is not None:
                seg = resize_instance_mask_to_hw(
                    seg,
                    scaled_hw,
                )

            seg_cache[root_name] = seg

            seg_binary = (
                seg > 0
            ).astype(np.int32)

            y_probs_cache[root_name] = (
                seg_binary.astype(np.float32)
                - 0.1
            )

            built_flows = binary_mask_to_2d_flow(
                seg
            )

            output = dynamics.compute_masks(
                built_flows,
                y_probs_cache[root_name],
                p=None,
                niter=200,
                cellprob_threshold=0.1,
                flow_threshold=0.0,
                do_3D=False,
                min_size=2,
                max_size_fraction=0.1,
                device=torch.device("cpu"),
            )

            if isinstance(output, (tuple, list)):
                recop_masks = output[0]
            else:
                recop_masks = output

            recop_mask_cache[root_name] = (
                recop_masks
            )

            img_path_cache[root_name] = (
                img_path
            )

        if len(seg_cache) == 0:
            raise ValueError(
                "No valid image + _seg.npy pairs found."
            )

        # Cache each preprocessed image
        for root_name in seg_cache:
            img_path = img_path_cache.get(
                root_name
            )

            if img_path is None:
                continue

            preprocessing_combinations = itertools.product(
                rgb_to_grey_list,
                aug_type_list,
            )

            for (
                rgb_to_grey,
                aug_type,
            ) in preprocessing_combinations:
                img_np = path_to_np_rgbconv(
                    path=img_path,
                    nd2_rgb_index=nd2_rgb_index,
                    dtype=np.float32,
                    prefer_norm_npy=False,
                    nd2_channel=hspc_nd2_chan,
                    rgb_to_grey=rgb_to_grey,
                    squeeze=True,
                    aug_type=aug_type,
                )

                if scale_factor is not None:
                    target_img_hw = (
                        seg_cache[root_name].shape
                    )
                else:
                    target_img_hw = None

                img_cache[
                    (
                        root_name,
                        rgb_to_grey,
                        aug_type,
                    )
                ] = resize_float_image_to_hw(
                    img_np,
                    target_img_hw,
                )

        return (
            seg_cache,
            y_probs_cache,
            recop_mask_cache,
            img_cache,
        )

    def eval_combo_cached(
        *,
        root_names,
        seg_cache,
        y_probs_cache,
        recop_mask_cache,
        img_cache,
        thresholds,
        rgb_to_grey,
        aug_type,
        thr_relative,
        minsize_frac_area,
        min_distance_frac_radius,
        gaussian_sigma,
        niter,
        med_cell_area,
        ninety_five_perc_area,
        img_type,
        print_image=False,
    ):
        rows = []

        for root_name in root_names:
            if root_name not in seg_cache:
                continue

            seg = seg_cache[root_name]
            y_probs = y_probs_cache[root_name]
            recop_mask = recop_mask_cache[root_name]

            img_np = img_cache[
                (
                    root_name,
                    rgb_to_grey,
                    aug_type,
                )
            ]

            cht_binary_np = np.ones_like(
                y_probs,
                dtype=np.int32,
            )

            (
                cc_label_mask,
                watershed_mask,
                fps_mask,
            ) = segment_cells_watershed_from_probs_rel(
                img_np=img_np,
                y_probs=y_probs,
                cell_prob=0.5,
                med_cell_area=med_cell_area,
                ninety_five_perc_area=ninety_five_perc_area,
                cht_binary_np=cht_binary_np,
                thr_relative=thr_relative,
                minsize_frac_area=minsize_frac_area,
                min_distance_frac_radius=min_distance_frac_radius,
                niter=niter,
                gaussian_sigma=gaussian_sigma,
            )

            for threshold in thresholds:
                (
                    ap_recop,
                    tp_recop,
                    fp_recop,
                    fn_recop,
                ) = [
                    to_scalar_float(value)
                    for value in average_precision(
                        seg,
                        recop_mask,
                        threshold=threshold,
                    )
                ]

                (
                    ap_cc,
                    tp_cc,
                    fp_cc,
                    fn_cc,
                ) = [
                    to_scalar_float(value)
                    for value in average_precision(
                        seg,
                        cc_label_mask,
                        threshold=threshold,
                    )
                ]

                (
                    ap_watershed,
                    tp_watershed,
                    fp_watershed,
                    fn_watershed,
                ) = [
                    to_scalar_float(value)
                    for value in average_precision(
                        seg,
                        watershed_mask,
                        threshold=threshold,
                    )
                ]

                (
                    ap_fps,
                    tp_fps,
                    fp_fps,
                    fn_fps,
                ) = [
                    to_scalar_float(value)
                    for value in average_precision(
                        seg,
                        fps_mask,
                        threshold=threshold,
                    )
                ]

                rows.append(
                    {
                        "file": root_name,
                        "threshold": float(
                            threshold
                        ),
                        "ap_recop": ap_recop,
                        "tp_recop": tp_recop,
                        "fp_recop": fp_recop,
                        "fn_recop": fn_recop,
                        "ap_cc": ap_cc,
                        "tp_cc": tp_cc,
                        "fp_cc": fp_cc,
                        "fn_cc": fn_cc,
                        "ap_watershed": ap_watershed,
                        "tp_watershed": tp_watershed,
                        "fp_watershed": fp_watershed,
                        "fn_watershed": fn_watershed,
                        "ap_fps": ap_fps,
                        "tp_fps": tp_fps,
                        "fp_fps": fp_fps,
                        "fn_fps": fn_fps,
                        "improvement_ap_watershed_minus_cc": (
                            ap_watershed - ap_cc
                        ),
                        "improvement_ap_fps_minus_cc": (
                            ap_fps - ap_cc
                        ),
                        "improvement_ap_fps_minus_watershed": (
                            ap_fps - ap_watershed
                        ),
                        "rgb_to_grey": rgb_to_grey,
                        "aug_type": aug_type,
                        "thr_relative": float(
                            thr_relative
                        ),
                        "minsize_frac_area": float(
                            minsize_frac_area
                        ),
                        "min_distance_frac_radius": float(
                            min_distance_frac_radius
                        ),
                        "gaussian_sigma": float(
                            gaussian_sigma
                        ),
                        "niter": int(niter),
                        "img_type": img_type,
                        "goal_diameter": goal_diameter,
                        "scale_factor": scale_factor,
                    }
                )

                print(
                    "WATERSHED IMPROVEMENT OVER FPS "
                    f"{ap_watershed - ap_fps}"
                )

                if print_image:
                    pass

        return rows

    root_names = [
        root_name
        for root_name in root_names
        if root_name is not None
    ]

    thresholds = [
        0.25,
        0.5,
        0.75,
    ]

    (
        seg_cache,
        y_probs_cache,
        recop_mask_cache,
        img_cache,
    ) = build_caches(
        root_names=root_names,
        root_dir=root_dir,
        rgb_to_grey_list=grid[
            "rgb_to_grey"
        ],
        aug_type_list=grid[
            "aug_type"
        ],
    )

    (
        med_cell_area,
        ninety_five_perc_area,
    ) = calc_med_cell_p95(
        mask=list(seg_cache.values())
    )

    print(
        f"post-resize med cell area {med_cell_area} "
        f"ninety_five_perc_area "
        f"{ninety_five_perc_area}"
    )

    complete_metrics = []

    parameter_combinations = itertools.product(
        grid["min_distance_frac_radius"],
        grid["minsize_frac_area"],
        grid["thr_relative"],
        grid["gaussian_sigma"],
        grid["rgb_to_grey"],
        grid["aug_type"],
    )

    for (
        min_distance_frac_radius,
        minsize_frac_area,
        thr_relative,
        gaussian_sigma,
        rgb_to_grey,
        aug_type,
    ) in parameter_combinations:
        print(
            f"Combo: rgb_to_grey={rgb_to_grey} | "
            f"aug_type={aug_type} | "
            f"thr_relative={thr_relative} | "
            f"minsize_frac_area="
            f"{minsize_frac_area} | "
            f"min_distance_frac_radius="
            f"{min_distance_frac_radius} | "
            f"gaussian_sigma={gaussian_sigma}",
            flush=True,
        )

        rows = eval_combo_cached(
            root_names=root_names,
            seg_cache=seg_cache,
            y_probs_cache=y_probs_cache,
            recop_mask_cache=recop_mask_cache,
            img_cache=img_cache,
            thresholds=thresholds,
            rgb_to_grey=rgb_to_grey,
            aug_type=aug_type,
            thr_relative=thr_relative,
            minsize_frac_area=minsize_frac_area,
            min_distance_frac_radius=min_distance_frac_radius,
            gaussian_sigma=gaussian_sigma,
            med_cell_area=med_cell_area,
            ninety_five_perc_area=ninety_five_perc_area,
            niter=20,
            print_image=False,
            img_type=img_type,
        )

        complete_metrics.extend(rows)

    metrics_df = pd.DataFrame(
        complete_metrics
    )

    metrics_df.to_csv(
        output_csv,
        index=False,
    )

    print(
        f"Saved {len(metrics_df):,} rows -> "
        f"{output_csv}"
    )


# Input directories
uw_dir = os.path.expanduser(
    "~/network/X/Labs/Blaser/share/shared_projects/"
    "AI_Manuscript_Images/labelled/uw_images"
)

cs_dir = os.path.expanduser(
    "~/network/X/Labs/Blaser/share/shared_projects/"
    "AI_Manuscript_Images/shared_splits/chem_screen"
)

k_dir = os.path.expanduser(
    "~/network/X/Labs/Blaser/share/shared_projects/"
    "AI_Manuscript_Images/shared_splits/keyence/"
    "all_img_split/train"
)

output_dir = os.path.expanduser(
    "~/network/X/Labs/Blaser/share/shared_projects/"
    "AI_Manuscript_Images/output/instance_seg_comp"
)

uw_grid = {
    "min_distance_frac_radius": [
        0.25,
        0.5,
    ],
    "minsize_frac_area": [
        0.25,
        0.50,
    ],
    "thr_relative": [
        0.1,
        0.2,
        0.4,
    ],
    # Retains the previous fixed sigma if the UW run is enabled.
    "gaussian_sigma": [
        1.0,
    ],
    "rgb_to_grey": [
        "pick_green",
    ],
    "aug_type": [
        "original",
        "normalize_original",
    ],
}

ownimg_grid = {
    "min_distance_frac_radius": [
        0.25,
        0.50,
        0.75,
    ],
    "minsize_frac_area": [
        0.25,
        0.50,
    ],
    "thr_relative": [
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.75,
    ],
    "gaussian_sigma": [
        0.25,
        0.5,
        0.75,
        1.0,
        1.25,
    ],
    "rgb_to_grey": [
        "pick_red",
    ],
    "aug_type": [
        "original",
        "normalize_original",
    ],
}

# run_loop(
#     root_dir=uw_dir,
#     output_dir=output_dir,
#     grid=uw_grid,
#     img_type="uw",
#     save_name="uw",
#     nd2_rgb_index="GR",
#     hspc_nd2_chan="G",
# )

# run_loop(
#     root_dir=cs_dir,
#     output_dir=output_dir,
#     grid=ownimg_grid,
#     img_type="chem_screen",
#     save_name="chem_screen",
#     nd2_rgb_index="GR",
#     hspc_nd2_chan="G",
#     goal_diameter=15,
# )

run_loop(
    root_dir=k_dir,
    output_dir=output_dir,
    grid=ownimg_grid,
    img_type="keyence",
    save_name="keyence",
    nd2_rgb_index="GR",
    hspc_nd2_chan="G",
    goal_diameter=None,
)
