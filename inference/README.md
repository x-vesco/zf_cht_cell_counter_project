# **cellpose_r_modeling**

The goal of `cellpose_r_modeling` is to train a computer vision model that can accurately count the number of fluorescent cells in zebrafish tails.

------------------------------------------------------------------------

### **Running Cell Counter Inference On Your Own Files**

### Currently available commands:

#### run_zf_counter.sh

-   This documentation is currently geared towards the Blaser laboratory and will be updated once I make this tool more usable by all by adding in a correct dependency system so I am not reliant on Conda envs.

1.  Access `~/network/X/Labs/Blaser/share/shared_projects/zf_counter_cmds` folder
    1.  run `cd ~/network/X/Labs/Blaser/share/shared_projects/zf_counter_cmds`
2.  Run the bash command below in the command-line
    1.  ***img_dir** -* directory where images are currently located
    2.  ***img_type** -* currently supported *runx1*-mCherry images
        1.  *chem_screen* - chemical screening images sourced with Perkin-Elmer Opera Phenix Plus Confocal Imaging System at an average resolution of 1806 × 1753 pixels (±449 × 454)
            1.  check this directory to see if images are similar: `~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/tail_image_annotations`
        2.  *keyence* - in-lab general experiments imaged with a Keyence BZ-X710 Fluorescence Microscope at a resolution of 640 × 480 pixels
            1.  check this directory to see if images are similar: `~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_temp_root`
        3.  ***mode*** - currently supported end-point of segmentation
            1.  *tail* - only runs inference to create CHT segmentation images with `_mask.png` ext
            2.  *full -* runs inference to segment CHT, segment and count HSPCs, save those images, and save the respective HSPC counts
        4.  ***inf_dir*** - the directory in which the images will be copied, inference will be ran, and counts will be saved
        5.  ***batch_size*** - \# of images inference is ran on at once, higher values (16 or 32) allow for faster running but smaller values (can be ran with batch_size = 1) allow for inference when there is less GPU availability

```{bash}
./run_zf_counter.sh \
  --img_dir "/path/to/images" \
  --img_type [chem_screen|keyence] \
  --mode [tail|full] \
  --inf_dir "/path/to/output" \
  --batch_size 16
```

3.  ***img_dir*** structure explanation (when `--mode full`):

```{bash}
inf_dir/                               # Main inference output directory
│
├── full_img_1.png                     # Original full-size image
├── full_img_1_mask.png                 # Segmentation mask for full_img_1 (CHT region)
├── full_img_2.png
├── full_img_2_mask.png
├── full_img_#_mask.png              
│
├── crop_and_rotated/                   # Cropped & rotated CHT regions
│   ├── img_1.png
│   ├── img_1_mask.png
│
├── patches/                            # Patches generated for HSPC model inference
│   ├── img_1_p0.png                    # Patch image
│   ├── img_1_p0_mask.png               # Patch CHT mask
│   ├── img_1_p0_probs.png              # Patch HSPC probability map
│
└── inf_dir_cellcounts_MM_DD_YYYY.csv # CSV: filename, cell counts, cell sizes
```
