from pathlib import Path
from typing import Optional, Union
import argparse
import json

import pandas as pd

from zf_cht_cell_counter.postproc.assemble import rebuild_stitched_from_fullsize

def _parse_cht_final_dim(value: Optional[str]) -> Optional[Union[int, tuple[int, int]]]:
    if value is None:
        return None

    value = value.strip()
    if value.lower() in {"none", ""}:
        return None

    if "," in value:
        parts = [p.strip() for p in value.split(",")]
        if len(parts) != 2:
            raise argparse.ArgumentTypeError(
                "cht_final_dim must be an int or two ints like '512,512'"
            )
        try:
            return (int(parts[0]), int(parts[1]))
        except ValueError as e:
            raise argparse.ArgumentTypeError(
                "cht_final_dim tuple values must be integers"
            ) from e

    try:
        return int(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(
            "cht_final_dim must be an int, 'H,W', or None"
        ) from e


def rebuild_stitched_from_manifest(
    manifest: Union[pd.DataFrame, str, Path],
    *,
    recreate_overlap: bool = True,
    patch_height: Optional[int] = None,
    cht_final_dim: Optional[Union[int, tuple[int, int]]] = None,
    rotation_marigin: Optional[float] = None,
) -> pd.DataFrame:
    if isinstance(manifest, (str, Path)):
        manifest_df = pd.read_csv(Path(manifest).expanduser().resolve())
    else:
        manifest_df = manifest.copy()

    required_cols = {"file_path", "validation_dir", "geom_config_path"}
    missing = required_cols - set(manifest_df.columns)
    if missing:
        raise ValueError(f"Manifest is missing required columns: {sorted(missing)}")

    out_rows = []
    for idx, row in manifest_df.iterrows():
        validation_dir = row.get("validation_dir", None)
        file_path = row.get("file_path", None)
        geom_cfg = row.get("geom_config_path", None)

        if pd.notna(validation_dir) and str(validation_dir).strip() != "":
            source_dir = Path(str(validation_dir)).expanduser().resolve()
        elif pd.notna(file_path) and str(file_path).strip() != "":
            source_dir = Path(str(file_path)).expanduser().resolve().parent
        else:
            out_rows.append({
                "row_idx": int(idx),
                "status": "error",
                "error": "Both validation_dir and file_path are missing/empty.",
            })
            continue

        target_dir = source_dir.parent / "stitched_alt"
        geom_config = None
        if pd.notna(geom_cfg) and str(geom_cfg).strip() != "":
            geom_config = Path(str(geom_cfg)).expanduser().resolve()

            res = rebuild_stitched_from_fullsize(
                source_dir=source_dir,
                geom_config=geom_config,
                target_dir=target_dir,
                recreate_overlap=recreate_overlap,
                patch_height=patch_height,
                cht_final_dim=cht_final_dim,
                rotation_marigin=rotation_marigin,
            )
            out_rows.append({
                "row_idx": int(idx),
                "source_dir": str(source_dir),
                "geom_config": str(geom_config) if geom_config is not None else None,
                "stitched_dir": res["stitched_dir"],
                "dict_path": res["dict_path"],
                "n_images": int(res["n_images"]),
            })

    return pd.DataFrame(out_rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Rebuild stitched outputs from a manifest CSV."
    )
    parser.add_argument(
        "manifest",
        type=str,
        help="Path to manifest CSV with file_path, validation_dir, geom_config_path",
    )
    parser.add_argument(
        "--no-recreate-overlap",
        action="store_true",
        help="Disable recreate_overlap",
    )
    parser.add_argument(
        "--patch-height",
        type=int,
        default=None,
        help="Optional patch height override",
    )
    parser.add_argument(
        "--cht-final-dim",
        type=_parse_cht_final_dim,
        default=None,
        help="Optional int or H,W tuple, e.g. 512 or 512,512",
    )
    parser.add_argument(
        "--rotation-margin",
        type=float,
        default=None,
        help="Optional rotation margin override",
    )
    parser.add_argument(
        "--out-csv",
        type=str,
        default=None,
        help="Optional output CSV path for results",
    )
    parser.add_argument(
        "--out-json",
        type=str,
        default=None,
        help="Optional output JSON path for results",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    out_df = rebuild_stitched_from_manifest(
        args.manifest,
        recreate_overlap=not args.no_recreate_overlap,
        patch_height=args.patch_height,
        cht_final_dim=args.cht_final_dim,
        rotation_marigin=args.rotation_margin,
    )

    print(out_df)

    if args.out_csv is not None:
        out_csv = Path(args.out_csv).expanduser().resolve()
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_csv, index=False)

    if args.out_json is not None:
        out_json = Path(args.out_json).expanduser().resolve()
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps(out_df.to_dict(orient="records"), indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()

