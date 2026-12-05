# Run all pipeline scripts in order from the project root directory.

scripts <- c(
  "code/01_cleaning_and_eda.R",
  "code/02_rfm_preparation.R",
  "code/03_rfm_clustering.R",
  "code/04_mars_prediction.R",
  "code/05_gam_prediction.R"
)

for (s in scripts) {
  cat("\n=== Running:", s, "===\n")
  source(s, local = new.env(parent = globalenv()))
}

cat("\nDone.\n")
