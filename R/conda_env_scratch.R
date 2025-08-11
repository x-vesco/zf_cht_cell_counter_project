library(reticulate)

reticulate::use_condaenv("cellpose", required = TRUE)
reticulate::py_discover_config()
