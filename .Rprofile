Sys.setenv(LD_LIBRARY_PATH = paste(
  file.path(Sys.getenv(RETICULATE_PYTHON), "lib"),
  Sys.getenv("LD_LIBRARY_PATH"),
  sep = ifelse(.Platform$OS.type == "windows", ";", ":")
))
print(LD_LIBRARY_PATH)
