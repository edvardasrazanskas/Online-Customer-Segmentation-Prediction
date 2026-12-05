## Dataset

- **Source:** [UCI Online Retail Dataset](https://archive.ics.uci.edu/ml/datasets/Online+Retail) (`data/raw/Online Retail.csv`, 541,909 raw transaction lines, 1 Dec 2010 – 9 Dec 2011).

## Repository Structure

```text
data-mining/
├── code/
│   ├── 0_run_all.R                   # Master script: runs steps 01–05 in order
│   ├── 01_cleaning_and_eda.R         # Step 1: Data cleaning, shared RDS files & cleaned EDA
│   ├── 02_rfm_preparation.R          # Step 2: Build RFM, ERFM & future net revenue tables
│   ├── 03_rfm_clustering.R           # Step 3: K-Means & Ward clustering (RFM vs. ERFM)
│   ├── 03b_clustering_diagnostics.R  # Optional: Clustering sensitivity & robustness checks
│   ├── 04_mars_prediction.R          # Step 4: MARS hyperparameter tuning & test evaluation
│   └── 05_gam_prediction.R           # Step 5: GAM hyperparameter tuning & test evaluation
├── data/
│   ├── raw/                          # Original Online Retail.csv (unchanged)
│   ├── intermediate/                 # Shared cleaned RDS files (all_purchases, valid_transactions)
│   ├── final/                        # Customer-level feature & target RDS files
│   └── output/                       # CSV results from clustering and predictive models
├── figures/                          # Paper & diagnostic PNG figures by 
```

---

## How to Run the Pipeline

Run the entire pipeline in one command from the **project root directory**:

```r
source("code/0_run_all.R")
```

Or run individual scripts in order:

```r
source("code/01_cleaning_and_eda.R")
source("code/02_rfm_preparation.R")
source("code/03_rfm_clustering.R")
source("code/04_mars_prediction.R")
source("code/05_gam_prediction.R")

### Required R Packages
`tidyverse`, `lubridate`, `scales`, `cowplot`, `cluster`, `earth`, `mgcv`, `pROC`
