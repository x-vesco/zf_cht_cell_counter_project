# **configs**

## Guide to generating .config files for this project

### interactive

Same as before where we need to run `conda activate zf_cht_cell_counter_test`. We can generate .config files for both `run_count` and `train_count`

First, if you have very clean file paths you can use the argument `--specify_images interactive` in your `run_count` or `train_count` command.

This tool interactively allows for file exclusion and variable parsing, but it relies on underscore logic so file paths must have consistent use of file paths with examples seen below.

```         
ex_dir1/   # Original Image Dir
│
├── cntrl_mcherry_inX_mtd_96hpf_07022024_red_14.png   
├── runx_gfp_inX_mtd_48hpf_08024024_red_06.png
├── runx_mcherry_inX_mtd_96hpf_09021024_red_09.png
├── runx_gfp_inX_mtd_48hpf_102424_red_4.png
├── cntrl_mcherry_inX_mtd_72hpf_08232025_red_225.png

ex_dir2/   
│
├── MAX_hgfa_cq_47.png   
├── MAX_hgfa_rap_3.png
├── MAX_hgfa_cont_26.png


WONT_WORK_dir2/   
│
├── hgfa_cq_47.png   
├── rap_3.png
├── runx_mcherry_inX_mtd_96hpf_09021024_red_09.png
```

### .config file

To generate a .config file, you first need to run the command for the given image directory.\
To do this, please run `conda activate zf_cht_cell_counter_test` and run in your terminal:

```{bash}
gen_config --img_dir /path/to/images
```

The default name of this config file will be `zf_counter_config.csv` but this 
can be changed with the arg `--out_csv`.

Lastly, you can choose if `usable` will default as `True` or  `False` with the arg 
`--usable True` or `--usable False` Access this .csv, which will look like.  

| filename            | usable |
|---------------------|--------|
| MAX_hgfa+cq14.png   | TRUE   |
| MAX_hgfa-rap21.png  | TRUE   |
| MAX_hgfa+cont19.png | TRUE   |
| MAX_hgfa-cq47.png   | TRUE   |
| MAX_hgfa-rap8.png   | TRUE   |

Access this .csv, change the images to the correct `usable` tag and then run
`run_count` or `train_count` with that directory as the `img_dir`. and
the arg `--specify_images config`

**Note**: Ensure this is the only csv in the directory, as other csvs may
confuse the parsing logic.
