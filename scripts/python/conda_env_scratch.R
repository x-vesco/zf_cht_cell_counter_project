library(reticulate)

## setting python path as cellpose
Sys.setenv(RETICULATE_PYTHON="/workspace/python/anaconda3/envs/cellpose/bin/python")

## making sure using correct conda env
use_python("/workspace/python/anaconda3/envs/cellpose/bin/python", required = TRUE)

use_condaenv("cellpose", required = TRUE)

## making sure actually runs
py_run_string("import sys
from cellpose import core, utils, io, models, metrics
print(sys.version)")

conda_list()

py_run_string("import os; print(os.environ)")

use_condaenv("cellpose", required = TRUE)

Sys.setenv(CONDA_DEFAULT_ENV = "cellpose")

py_run_file("~/xavier_workspace/cellpose_r_modeling/scripts/python/opt_low_res_images_loop.py")
