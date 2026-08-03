# **zf_cht_cell_counter_project**

The goal of `zf_cht_cell_counter_project` is to train a computer vision model that can accurately count the number of fluorescent cells in zebrafish tails.

------------------------------------------------------------------------

## Running Cell Counter Inference On Your Own Files: Available commands:

For all commands please access: this conda env `zf_cht_cell_counter_test`

In **terminal**, run `conda activate zf_cht_cell_counter_test`

**Note:** If you are experiencing errors related to cuda, please run `unset LD_LIBRARY_PATH` in the terminal, and then run `echo "$LD_LIBRARY_PATH` to confirm there is no conflicting shared library.\
If there are no set paths, there should be no output printeds.

For more information on generating configuration files and using the interactive file chooser, see [CONFIGS.md](md/CONFIGS.md).

To learn how to create and use `.roi` files in ImageJ to **gauge model fit**, see [ROI.md](md/ROI.md).

### run_count

-   This documentation is currently geared towards the Blaser laboratory and will be updated once I make this tool more usable by all by adding in a correct dependency system so I am not reliant on Conda envs.

    1.  ***img_dir** -* directory where images are currently located
    2.  ***img_type** -* currently supported *runx1*-mCherry images
        1.  *chem_screen* - chemical screening images sourced with Perkin-Elmer Opera Phenix Plus Confocal Imaging System at an average resolution of 1806 × 1753 pixels (±449 × 454)
            1.  check this directory to see if images are similar: `~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/tail_image_annotations`
        2.  *keyence* - in-lab general experiments imaged with a Keyence BZ-X710 Fluorescence Microscope at a resolution of 640 × 480 pixels
            1.  check this directory to see if images are similar: `~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_temp_root`
        3.  *combined* - this model was designed on combined directories that may not fit either use-case, but are still HSPC reporter lines within the CHT
            1.  as of right now, the *tail* model toggles between the *chem_screen* and *keyence* images based on size
            2.  the HSPC model is trained on cells from both the *keyence* and *chem_screen* sources and runs three different tail models depending on the max dimension (\<= 640 pixels), (\> 640, \<= 2040 pixels), and (\>2048 pixels) to get CHT segmentation and then runs each HSPC patch on a model trained on all currently annotated HSPCs (from Keyence and Chem Screen)
        4.  *self_trained*: provide .json of newly trained models from `train_zf_counter` -
            1.  if planning to using this function, please keep models `(_ckpt.pth)` and model .json in same location or change filepaths if moved in main .json
    3.  ***mode*** - currently supported end-point of segmentation
        1.  *tail* - only runs inference to create CHT segmentation images with `_mask.png` ext
        2.  *full -* runs inference to segment CHT, segment and count HSPCs, save those images, and save the respective HSPC counts
    4.  ***inf_dir*** - the directory in which the images will be copied, inference will be ran, and counts will be saved
    5.  ***json_path*** - if using *self_trained* need to provide full path to `train_zebrafish_counter_mm_dd_yyyy.json`
        1.  note: please make sure .json and model paths (\_ckpt.pth) in this file are updated these files if have been moved
    6.  ***batch_size*** - \# of images inference is ran on at once, higher values (16 or 32) allow for faster running but smaller values (can be ran with batch_size = 1) allow for inference when there is less GPU availability
    7.  **specify_images** – how to specify which images are used during inference
        -   Valid values:
            -   `interactive` – launches an interactive CLI tool that allows for file exclusion and variable parsing
            -   `config` – requires a `zf_counter_config.csv` in `img_dir` with columns **(file, run)**, where:
                -   `file` is the filename
                -   `run` is a boolean (`TRUE`/`FALSE`) indicating whether the image should be processed
                -   this config file can be created by first running `gen_config` with the `--img_dir` argument
                -   *note: no figure creation currently supported in this mode*
            -   `none` – runs inference on all images
        -   default: `"none"`
    8.  **roi_dir** – directory containing ImageJ `.roi` files used for comparison points
        -   used if running **inter-human agreement analysis** without segmented cells
        -   defaults to `None`

#### **Options**

```         
run_count \
  --img_dir "/path/to/images" \
  --img_type [chem_screen|keyence|combined] \
  --mode [tail|full] \
  --inf_dir "/path/to/output" \
  --json_path 'path/to/train_zebrafish_counter_mm_dd_yyyy.json'
  --batch_size 16
  --specify_images [interactive|config|none]
  --roi_dir  "/path/to/images.roi"
```

#### Examples

For **all examples**: 1st run in terminal: `conda activate zf_cht_cell_counter_test`

(zf_cht_cell_counter_test) should now be to the left of your user ID on the command line

##### **Keyence**

2nd, copy below into the command line:

```         
run_count \
  --img_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/testing_keyence_dir" \
  --img_type keyence \
  --mode full \
  --inf_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/keyence_inference" \
  --batch_size 16
```

##### **Chem Screen**

```         
run_count \
  --img_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/testing_chemscreen_dir" \
  --img_type chem_screen \
  --mode full \
  --inf_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/chemscreen_inference" \
  --batch_size 16
```

##### **Combined Approach**

```         
run_count \  
  --img_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/testing_combined_dir" \  
  --img_type combined \  
  --mode full \  
  --inf_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/combined_inference" \   
  --batch_size 16 
```

#### ***inf_dir*** Structure Explanation (when `--mode full`):

```         
inf_dir/                                # Main inference output directory
│
├── full_img_1.png                      # Original full-size image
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
├── stitched/                           # Patches generated for HSPC model inference
│   ├── img_1.png                       # Stitched full image of predicted CHT bounding box
│   ├── img_1_mask.png               
│   ├── img_1_cellseg.png               # Image showing the predicted cells (unique colors) stacked on top, with the image displayed below
│
└── inf_dir_cellcounts_MM_DD_YYYY.csv # CSV: filename, cell counts, cell sizes
```

### train_count

Please make sure that `zf_cht_cell_counter_test` is the Conda enviroment!

#### **Paths, Models, + Modes**

| Argument | Type / Default | Description / Choices |
|------------------------|------------------------|------------------------|
| `--img_dir` | `str`, default = `Path.cwd()` | **Image directory**: All images in this directory will be evaluated. |
| `--inf_dir` | `str`, default = `Path.cwd() / "inference"` | **Inference directory**: Images with HSPC (`_seg.npy`) and CHT (`_mask.png`) annotations are copied here; cell counts are written here. |
| `--model_dir` | `str`, default = `Path.cwd() / "models"` | **Model directory**: Where the fine-tuned model state-dict and its `.json` live. If you want to reuse the model later, keep this directory stable. |
| `--cht_starting_model` | `str`, default = `"keyence"` | CHT foundational model by image type. Choices: `"keyence"`, `"chem_screen"`, `"none"`. |
| `--hspc_starting_model` | `str`, default = `"keyence"` | HSPC foundational model by image type. Choices: `"keyence"`, `"chem_screen"`, `"combined"`, `"none"`. |
| `--mode` | `str`, default = `"full"` | Running mode. Valid: `tail` (outputs CHT `*_mask.png`) or `full` (CHT + HSPC tiles + CSV counts). |

#### Image-type Clarifications:

-   *keyence*: Runx-mCherry 640×480 (Blaser microscope). Denser HSPCs; consistent orientation.

-   *chem_screen*: Runx-mCherry \~1806 × 1753 (±449 × 454). More spaced out; large black regions.

-   *combined* (HSPC only): trained on both image sets, robust default.

-   *none*: start without pretrained weights.

#### Training Hyperparameters:

| Argument | Type / Default | Description |
|------------------------|------------------------|------------------------|
| `--cht_lr` | `float`, default = `5e-5` | Learning rate for **CHT** model finetuning. |
| `--hspc_lr` | `float`, default = `5e-5` | Learning rate for **HSPC** model finetuning. |
| `--cht_number_non_improve` | `int`, default = `10` | Early-stopping patience for CHT: number of epochs allowed without improvement on test loss. |
| `--hspc_number_non_improve` | `int`, default = `20` | Early-stopping patience for HSPC. |
| `--cht_train_aug_multiply` | `int`, default = `5` | Number of augmented images per **CHT** training full image. |
| `--hspc_train_aug_multiply` | `int`, default = `3` | Number of augmented images per **HSPC** training tile. |
| `--cht_batch_size` | `int`, default = `8` | Batch size for CHT predictions. Larger is faster but uses more VRAM. |
| `--hspc_batch_size` | `int`, default = `16` | Batch size for HSPC predictions. Tiles are smaller ⇒ can use higher batch size. |
| `--perc_test` | `float`, default = `0.1` | Fraction of images used for **in-training testing**. |
| `--perc_val` | `float`, default = `0.1` | Fraction of images used for **post-training validation**. |

#### Augmentation Options:

*Note: these specifications are only applicable to training without a starting model (`none`)*

Both --cht_aug_type and --hspc_aug_type accept the same choices:

-   *original* — H/V flips

-   *normalize_original* — H/V flips + normalize

-   *just_rotation* — ±30° rotation

-   *normalize_rotation* — ±30° rotation + normalize

-   *flip_rotate* — H/V flips + ±45° rotation + blur

-   *original_hspcs* — 50% vertical flip

#### Color Handling:

*Note: these specifications are only applicable to training without a starting model (`none`)*

| Argument | Choices / Default | Meaning |
|------------------------|------------------------|------------------------|
| `--rgb_to_grey` | `rgb`, `stdgreyconv`, `learn_grey` (default = `stdgreyconv`) | Global color handling: `rgb`=3-channel; `stdgreyconv`=fixed 0.299/0.587/0.114; `learn_grey`=1×1 conv. |
| `--cht_rgb_to_grey` | same choices | **Override** for CHT only; falls back to `--rgb_to_grey` if not provided. |
| `--hspc_rgb_to_grey` | same choices | **Override** for HSPC only; falls back to `--rgb_to_grey`. |

#### Model Architectures:

*Note: these specifications are only applicable to training without a starting model (`none`)*

| Argument | Default | Options & Notes |
|------------------------|------------------------|------------------------|
| `--cht_model_architecture` | `Unet` | `'Unet'`: classic U-Net (strong default) • `'attention'`: Attention U-Net (focus skip connections on CHT areas) • `'r2unet'`: Recurrent Residual U-Net (reportedly better for low contrast; may underperform here) • `'small_unet'`: lightweight U-Net for limited VRAM / large tiles. |
| `--hspc_model_architecture` | `Unet` | Same choices/notes as above. |

#### Cutoff:

*Note: these specifications are only applicable to training without a starting model (`none`)*

| Argument | Type / Default | Description |
|------------------------|------------------------|------------------------|
| `--cutoff` | `int`, default = `2048` | Pixel-size cutoff (max dimension) for routing images to **small vs large** CHT model. |

#### ***inf_dir*** Structure Explanation (when `--mode full`):

```         
inf_dir/                      # inference output root
├─ full_img_001.png
├─ full_img_001_mask.png
├─ full_img_002.png
├─ full_img_002_mask.png
│
├─ crop_and_rotated/          # per-image CHT crops (aligned + rotated)
│  ├─ train/
│  ├─ test/
│  ├─ validation/
│  ├─ **MM_DD_YYY.csv         # instance segmentation metrics
│  └─ stitched/               # stitched validation inference
│     ├─ img_001.png          # stitched CHT ROI (composite)
│     ├─ img_001_mask.png     # predicted CHT mask
│     └─ img_001_cellseg.png  # instances (unique colors) below image
│
├─ full_img_split/            # full images routed by split (e.g., small/large)
│  ├─ train/
│  ├─ test/
│  └─ validation/
│
├─ patches/                   # tile patches used for HSPC model
│  ├─ train/
│  ├─ test/
│  └─ validation/
│
└─ train_zebrafish_counter_YYYY_MM_DD.json # Run config: models, params, paths
```

#### Examples

##### **Keyence**

```         
train_count \
  --img_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/rename_keyence_dir" \
  --inf_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/fullimg_keyence" \
  --model_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/fullimg_keyence" \
  --mode full \
  --cht_starting_model keyence \
  --hspc_starting_model keyence 
```

##### **Chem Screen**

```         
train_count \
  --img_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/rename_chemscreen_dir" \
  --inf_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/fullimg_chemscreen" \
  --model_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/fullimg_chemscreen" \
  --mode full \
  --cht_starting_model chem_screen \
  --hspc_starting_model chem_screen 
```

##### **No Pre-Trained**

```         
train_count \
  --img_dir "$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/rename_combined_dir" \
  --inf_dir "$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/fullimg_combined" \
  --mode full \
  --cht_starting_model none \
  --hspc_starting_model none \
  --cht_model_architecture Unet \
  --hspc_model_architecture Unet \
  --rgb_to_grey stdgreyconv \
  --cht_aug_type normalize_rotation \
  --hspc_aug_type flip_rotate \
  --cutoff 2048 \
  --cht_lr 1e-4 \
  --hspc_lr 1e-4 \
  --cht_number_non_improve 10 \
  --hspc_number_non_improve 20 \
  --cht_batch_size 8 \
  --hspc_batch_size 16 \
  --perc_test 0.10 \
  --perc_val 0.10
  
train_count \
  --img_dir "$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/all_chemscreen_imgs" \
  --inf_dir "$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/all_chemscreen_results" \
  --mode full \
  --model_dir "/workspace/ai_imaging_models/models" \
  --cht_starting_model none \
  --hspc_starting_model none \
  --cht_model_architecture Unet \
  --hspc_model_architecture Unet \
  --rgb_to_grey stdgreyconv \
  --cht_aug_type normalize_original \
  --hspc_aug_type normalize_original \
  --cutoff 2048 \
  --cht_lr 1e-4 \
  --hspc_lr 1e-4 \
  --cht_number_non_improve 10 \
  --hspc_number_non_improve 20 \
  --cht_batch_size 8 \
  --hspc_batch_size 16 \
  --perc_test 0.10 \
  --perc_val 0.10
```
