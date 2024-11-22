library(reticulate)

## setting python path as cellpose
Sys.setenv(RETICULATE_PYTHON="/workspace/python/anaconda3/envs/cellpose/bin/python")

## making sure using correct conda env
use_python("/workspace/python/anaconda3/envs/cellpose/bin/python", required = TRUE)

## making sure actually runs
py_run_string("import sys
from cellpose import core, utils, io, models, metrics
print(sys.version)")
