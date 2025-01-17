library(reticulate)
Sys.setenv(RETICULATE_PYTHON = "/workspace/python/anaconda3/envs/cellpose/bin/python")
reticulate::use_condaenv("cellpose", required = TRUE)

