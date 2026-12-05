# ONLINE RETAIL — RFM/ERFM + FUTURE OUTCOME
# Run SECOND, after code/data_analysis/01_cleaning_and_eda.R.
# Uses the SAME cleaned data. No repeated CSV reading or cleaning.

library(tidyverse)

# 1. Find the project root and read the EDA's shared cleaned files.
# Keep this script inside code/data_prep/.
project_root <- if (file.exists("data/intermediate/all_purchases.rds")) "." else ".."
raw_path <- file.path(project_root, "data", "raw", "Online Retail.csv")
intermediate_dir <- file.path(project_root, "data", "intermediate")
final_dir <- file.path(project_root, "data", "final")

purchase_file <- file.path(intermediate_dir, "all_purchases.rds")
transaction_file <- file.path(intermediate_dir, "valid_transactions.rds")

purchases <- readRDS(purchase_file)      # Positive purchases only
transactions <- readRDS(transaction_file) # Purchases + negative returns

# 2. Fixed time windows, agreed by the group.
# Observation: 9 months (Dec 2010–Aug 2011).
# Outcome: 3 months (Sep 2011–Nov 2011  + 9 December days).
start <- as.POSIXct("2010-12-01", tz = "UTC")
cutoff <- as.POSIXct("2011-09-01", tz = "UTC")
end <- as.POSIXct("2011-12-10", tz = "UTC")

obs_purchases <- purchases %>% filter(InvoiceDate >= start, InvoiceDate < cutoff)
obs_transactions <- transactions %>% filter(InvoiceDate >= start, InvoiceDate < cutoff)
future_transactions <- transactions %>% filter(InvoiceDate >= cutoff, InvoiceDate < end)

# 3. Historical behaviour: Recency and Frequency count PURCHASES only.
# ProductDiversity and AvgBasketUnits also describe actual purchases.
# Country is saved for interpretation; don't scale it as a numeric feature.
erfm <- obs_purchases %>% group_by(CustomerID) %>%
  summarise(
    Recency = as.integer(as.Date(cutoff) - max(as.Date(InvoiceDate))),
    Frequency = n_distinct(InvoiceNo),
    ProductDiversity = n_distinct(StockCode),
    AvgBasketUnits = sum(Quantity) / n_distinct(InvoiceNo),
    Country = first(Country),
    .groups = "drop"
  )

# 4. Monetary = historical NET merchandise revenue for each customer.
# Cancellation records already have negative Revenue and CustomerID.
# No exact invoice pairing is necessary for customer-level net totals.
historical_value <- obs_transactions %>% group_by(CustomerID) %>%
  summarise(Monetary = sum(Revenue), .groups = "drop")
erfm <- erfm %>% left_join(historical_value, by = "CustomerID") %>%
  select(CustomerID, Recency, Frequency, Monetary,
         ProductDiversity, AvgBasketUnits, Country)
rfm <- erfm %>% select(CustomerID, Recency, Frequency, Monetary)

# 5. Future outcome: net merchandise revenue during Sep–Nov 2011.
# Only customers already seen during observation are prediction candidates.
# If a customer has no future transactions, their future value is zero.
future <- future_transactions %>% group_by(CustomerID) %>%
  summarise(FutureNetRevenue = sum(Revenue), .groups = "drop")
model_data <- erfm %>% left_join(future, by = "CustomerID") %>%
  mutate(FutureNetRevenue = replace_na(FutureNetRevenue, 0))

# 6. Save inputs for clustering and prediction.
# IMPORTANT: high-value threshold comes from PREDICTIVE TRAINING customers,
# not the entire model_data; create labels after the train/test split.
saveRDS(rfm, file.path(final_dir, "observationRFM.rds"))
saveRDS(erfm, file.path(final_dir, "observationERFM.rds"))
saveRDS(future, file.path(final_dir, "futureNetRevenue.rds"))
saveRDS(model_data, file.path(final_dir, "customerModelData.rds"))

cat("\nRFM preparation complete!",
    "\nHistorical customers:", nrow(erfm),
    "\nCustomers with no future transactions:", sum(!erfm$CustomerID %in% future$CustomerID),
    "\nCustomers with negative historical Monetary:", sum(erfm$Monetary < 0),
    "\nCustomers with negative future revenue:", sum(model_data$FutureNetRevenue < 0),
    "\nSaved outputs to:", final_dir, "\n")

# CLUSTERING NOTE: Monetary may be negative due to returns.
# For scaling later, use sign(x) * log1p(abs(x)) instead of log1p(x).
