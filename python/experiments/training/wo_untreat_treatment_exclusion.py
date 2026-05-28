import json
from pathlib import Path
import pandas as pd
from zf_cht_cell_counter.config.model_setup import CS_GLOBAL_DEFAULT

base_dir = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images").expanduser().resolve()
cs_dir = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/combined_dirs/chem_screen_upd").expanduser().resolve()

matched_csv = cs_dir.parent / "cs_drug_map.csv"
matched_df = pd.read_csv(matched_csv)

cs_root_dir = str(base_dir / "shared_splits" / "chem_screen")
output_dir = base_dir / "output" / "own_lab_sweep" / "chem_screen" / "treatment_untreat_comb_sweep"

hspc_json = Path(CS_GLOBAL_DEFAULT["model_hspc"]).expanduser().resolve()
cht_json = Path(CS_GLOBAL_DEFAULT["model_cht"]).expanduser().resolve()

def make_config_for_treatments(treatment_list, run_name):
    matched_df_filt = matched_df[
        matched_df["treatment"].isin(treatment_list)
    ].copy()

    matched_df_filt["treatment"] = pd.Categorical(
        matched_df_filt["treatment"],
        categories=treatment_list,
        ordered=True
    )

    matched_df_filt = matched_df_filt.sort_values("treatment")

    untreated_roots = set(
        matched_df.loc[
            matched_df["treatment"].eq("untreated"),
            "root_name"
        ]
        .dropna()
        .astype(str)
    )
    exclusions_by_treatment = {
        treatment: sorted(
            set(group["root_name"].dropna().astype(str)) | untreated_roots
        )
        for treatment, group in matched_df_filt.groupby("treatment", observed=True, sort=False)
    }
    model_variants = []

    for treatment, excluded in exclusions_by_treatment.items():

        model_variants.append({
            "name": f"{treatment}_cht",
            "mask_type": "tail",
            "starting_model": str(cht_json),
            "starting_model_hparams_only": True,
            "exclude_rootnames": excluded,
        })
      
        model_variants.append({
            "name": f"{treatment}_hspc",
            "mask_type": "hspc",
            "starting_model": str(hspc_json),
            "starting_model_hparams_only": True,
            "hspc_patch_dir": str(cs_root_dir),            
            "exclude_rootnames": excluded,
        })

    output_dir_i = output_dir / run_name

    return {
        "dataset": "treatment_split",
        "root_dir": str(cs_root_dir),
        "output_dir": str(output_dir_i),
        "model_dir": str(output_dir_i),
        "epochs": 200,

        "model_variants": model_variants,
    }
gpu0_treatments = ["ibrutinib", "quizartinib"]
gpu1_treatments = ["gilteritinib", "crenolanib", "dactinomycin"]

config_gpu0 = make_config_for_treatments(gpu0_treatments, "gpu0")
config_gpu1 = make_config_for_treatments(gpu1_treatments, "gpu1")

gpu0_config_path = cs_dir.parent / "wo_untreat_treatment_sweep_config_gpu0.json"
gpu1_config_path = cs_dir.parent / "wo_untreat_treatment_sweep_config_gpu1.json"
gpu0_config_path.write_text(json.dumps(config_gpu0, indent=2))
gpu1_config_path.write_text(json.dumps(config_gpu1, indent=2))

print(gpu0_config_path)
print(gpu1_config_path)
