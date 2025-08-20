import os
import re
import inquirer
from inquirer.themes import GreenPassion
from pathlib import Path
import pandas as pd
import argparse

def interactive_file_variable_chooser(target_dir):
    # --- collect filenames and split parts ---
    filepaths = []
    used_stems = set() 
    for f in os.listdir(target_dir):
        if not os.path.isfile(os.path.join(target_dir, f)):
            continue
        # check extension
        if not f.lower().endswith((".png", ".tif", ".tiff", ".jpeg", ".jpg")):
            continue
        # skip masks
        if f.endswith("mask.png"):
            continue
        
        stem = Path(f).stem
        if stem not in used_stems:
            used_stems.add(stem)
            filepaths.append(f)
    
    stems = [Path(f).stem for f in filepaths] ## get stems first so we don't have those in variables
    split_paths = [s.split('_') for s in stems]
    
    assert split_paths, "No files found."
    assert all(len(sp) == len(split_paths[0]) for sp in split_paths), \
           "Using '_' separation, some filepaths had more terms."
    
    # columns-by-position across all files
    cols = list(zip(*split_paths))  # tuple per term position
    
    # build term schema
    terms = []
    for idx, col_values in enumerate(cols):
        term_entry = {
            "key": f"term{idx+1}",
            "type": "categorical",
            "examples": sorted(set(col_values))
        }
        terms.append(term_entry)
    
     ## files with False default 
    files = {fname: False for fname in filepaths}
    
    config = {
        "terms": terms,
        "files": files
    }
    
     ## users pick files to run
    file_multi = [
        inquirer.Checkbox(
            "select_files",
            message="Select files to RUN (space=toggle, enter=confirm)",
            choices=sorted(filepaths),  
            default=sorted(filepaths),     
        )
    ]
    multi_ans = inquirer.prompt(file_multi, theme=GreenPassion())
    selected = set(multi_ans.get("select_files", []))
    
     ## map T/F back to config file
    for fname in config["files"]:
        config["files"][fname] = (fname in selected)
    
    for idx, term in enumerate(config['terms']):
        # show a few example values from this term position across files
        col_values = cols[idx]
        examples = sorted(set(col_values))[:8]
    
        print("Naming and categorizing the following variable found in the filepaths")
        print(f"Example filepath: {filepaths[0]}")
        print(f"Term {idx+1} examples: {examples}")
    
        term_qs = [
            inquirer.Text(
                'key',
                message="Which variables will be used to ",
                default=term.get('key', f"term{idx+1}")
            ),
            inquirer.List(
                'type',
                message="Variable type",
                choices=["categorical", "boolean", "number"],
                default=term.get('type', "categorical"),
            ),
        ]
        term_ans = inquirer.prompt(term_qs, theme=GreenPassion())
        # write back into the same dict
        term['key'] = term_ans['key']
        term['type'] = term_ans['type']
    
        
    df = pd.DataFrame(split_paths, columns = [t["key"] for t in config["terms"]])     
    df.insert(0, "file", filepaths)  # same order as split_paths
    df.insert(1, "run", df["file"].map(config["files"]).fillna(False).astype(bool))
    
    # number (incl. scientific notation) anywhere in the cell
    NUM_RE = r'([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)'
    
    ## go through dataframe and extract necessary dfs
    for term in config["terms"]:
        if term["type"] == "number":
            col = term["key"]
            if col in df.columns:
                df[col] = (
                    df[col].astype(str)
                          .str.extract(NUM_RE, expand=False)
                          .astype(float))
    exp_var_qs = [
        inquirer.Checkbox(
            'exp_var',
            message="Select one or more experimental variables:",
            choices=df.columns.tolist(),
        ),
    ]
    answers = inquirer.prompt(exp_var_qs)
    selected = answers.get('exp_var', [])
    
    if len(selected) > 1:
        handling_q = [
            inquirer.List(
                'multi_var_handling',
                message="You selected multiple variables. How should I handle them?",
                choices=[("Facet together (multi-panel plot)", "facet"),
                         ("Run separate analyses per variable", "seperate")
                         ],
                default = "facet",
            ),
        ]
        answers.update(inquirer.prompt(handling_q))
    else:
         ## default to single variable
        answers['multi_var_handling'] = "single"
        
        ## now saving to config dict so we can pass to analysis
    config['exp_var'] = selected
    config['multi_var_handling'] = answers['multi_var_handling']                          
                          
    return config, df

