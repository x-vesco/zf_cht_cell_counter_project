# **cellpose_r_modeling**

The goal of `cellpose_r_modeling` is to train a computer vision model that can accurately count the number of fluorescent cells in zebrafish tails.

---

### **Steps to Use This Project**

1. **Prepare Train/Test Directories**  
   Run `/scripts/R/loading_current_annot_files_cellpose.R` to create train and test directories for analysis.

2. **Train Models**  
   Use `/scripts/python/opt_low_res_images_loop.py` to train models on the images with varying parameters.  
   - Before running, initialize the Conda environment:
     ```bash
     conda activate cellpose
     ```
   - Then execute the script:
     ```bash
     python <parent_directory>/scripts/python/opt_low_res_images_loop.py
     ```

3. **Analyze Results**  
   Use `/scripts/R/low_res_inital_analysis.Rmd` for preliminary data analysis.  
   - This script depends on the output file generated during model training.
   - file location: /home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output

---

### **Directory Structure**

- **`/scripts/R`**  
  Contains R scripts for creating directories and analyzing results.
  
- **`/scripts/python`**  
  Contains Python scripts for model training.

- **`/output`**  
  Stores results generated from the analysis.


