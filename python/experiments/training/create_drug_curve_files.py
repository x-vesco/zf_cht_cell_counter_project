import pandas as pd
from pathlib import Path
import re

def strip_known_suffixes(filename: str) -> str:
    for suf in ["_seg.npy", "_weight.npy", "_mask.png", ".json", ".roi", ".tif", ".tiff", ".png", ".npy"]:
        if filename.endswith(suf):
            return filename[:-len(suf)]
    return filename


def parse_file_info(filename: str):
    well_match = re.match(r"^([A-P]\d{1,2})_", filename)
    date_match = re.search(r"_(\d{8})(?:_|\.|$)", filename)

    return {
        "filename": filename,
        "root_name": strip_known_suffixes(filename),
        "well": well_match.group(1) if well_match else None,
        "date": date_match.group(1) if date_match else None,
    }


def match_plate_df_to_files(plate_df: pd.DataFrame, search_dir, date_tag: str):
    search_dir = Path(search_dir).expanduser().resolve()

    files = [p.name for p in search_dir.iterdir() if p.is_file()]
    file_df = pd.DataFrame([parse_file_info(f) for f in files])

    # keep only files from the requested date
    file_df = file_df[file_df["date"] == date_tag].copy()

    plate_df = plate_df.copy()
    plate_df["well"] = plate_df["well"].astype(str)

    matched_df = plate_df.merge(
        file_df[["well", "date", "root_name"]],
        on="well",
        how="left",
    )

    not_found_df = matched_df[matched_df["root_name"].isna()].copy()

    treatment_lists = {
        treatment: grp["root_name"].dropna().drop_duplicates().tolist()
        for treatment, grp in matched_df.groupby("treatment")
    }

    return matched_df, treatment_lists, not_found_df


def match_two_plates(plate_df_12092025, plate_df_08292025, search_dir):
    matched_1209, lists_1209, not_found_1209 = match_plate_df_to_files(
        plate_df_12092025, search_dir, "12092025"
    )

    matched_0829, lists_0829, not_found_0829 = match_plate_df_to_files(
        plate_df_08292025, search_dir, "08292025"
    )

    matched_all = pd.concat([matched_1209, matched_0829], ignore_index=True)
    not_found_all = pd.concat([not_found_1209, not_found_0829], ignore_index=True)

    all_treatments = sorted(set(matched_all["treatment"]))
    treatment_lists_all = {
        treatment: matched_all.loc[
            matched_all["treatment"] == treatment, "root_name"
        ].dropna().drop_duplicates().tolist()
        for treatment in all_treatments
    }

    return matched_all, treatment_lists_all, not_found_all


base_dir = Path(
    "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images"
).expanduser().resolve()

cs_dir = base_dir / "combined_dirs"/ "chem_screen_upd"
drug_found_map = cs_dir.parent / "cs_drug_map.csv"
drug_no_map = cs_dir.parent / "cs_drug_not_found.csv"

csv_08292025 =  base_dir / "08292025_images_and_analysis" / "08282025_analysis.csv"
csv_12092025 = base_dir / "08292025_images_and_analysis" / "08282025_analysis.csv

def create_ex(path: Path) -> Path:
    path = Path(path)

    if path.is_dir():
        return path.parent / f"{path.name}_ex"
    else:
        return path.parent / f"{path.stem}_ex{path.suffix}"

if EXAMPLE:
    cs_dir = create_ex(cs_dir)
    drug_found_map = create_ex(drug_found_map)
    drug_no_map = create_ex(drug_no_map)
    csv_08292025 = create_ex(csv_08292025)
    csv_12092025 = create_ex(csv_12092025)
  
plate_df_12092025 = pd.read_csv(csv_12092025)
plate_df_08292025 = pd.read_csv(csv_08292025)
matched_all, treatment_lists, not_found_df = match_two_plates(
    plate_df_12092025,
    plate_df_08292025,
    cs_dir,
)

print(matched_all)
matched_all.to_csv(drug_found_map, index=False)
not_found_df.to_csv(drug_no_map, index=False)
