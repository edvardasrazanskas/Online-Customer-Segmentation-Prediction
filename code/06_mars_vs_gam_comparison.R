# ============================================================
# MARS vs GAM: Partial Effect Comparison on a Common Scale
# Plots the CV-selected MARS and GAM models on the SAME x-axis
# (raw predictor values) and SAME y-axis (predicted probability).
# ============================================================

library(dplyr)
library(ggplot2)
library(scales)
library(earth)
library(mgcv)

# ------------------------------------------------------------
# 1. Data load, 80/20 split & transforms
#    (Reused from code/04_mars_prediction.R & code/05_gam_prediction.R)
# ------------------------------------------------------------
project_root <- if (file.exists("data/final/customerModelData.rds")) "." else ".."
fig_dir <- file.path(project_root, "figures", "model_comparison")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)

model_data <- readRDS(file.path(project_root, "data", "final", "customerModelData.rds")) %>%
  mutate(CustomerID = as.character(CustomerID)) %>%
  filter(complete.cases(Recency, Frequency, Monetary, ProductDiversity, AvgBasketUnits, FutureNetRevenue))

set.seed(123)
train_idx  <- sample(seq_len(nrow(model_data)), size = floor(0.8 * nrow(model_data)))
train_data <- model_data[train_idx, ]

high_value_threshold <- as.numeric(quantile(train_data$FutureNetRevenue, probs = 0.80, na.rm = TRUE))
train_data <- train_data %>% mutate(high_value = as.integer(FutureNetRevenue >= high_value_threshold))

signed_log1p <- function(x) sign(x) * log1p(abs(x))
signed_sqrt  <- function(x) sign(x) * sqrt(abs(x))

add_transforms <- function(df, vars) {
  for (v in vars) {
    df[[paste0(v, "_raw")]]  <- df[[v]]
    df[[paste0(v, "_sqrt")]] <- if (v == "Monetary") signed_sqrt(df[[v]]) else sqrt(df[[v]])
    df[[paste0(v, "_log")]]  <- if (v == "Monetary") signed_log1p(df[[v]]) else log1p(df[[v]])
  }
  df
}

all_vars   <- c("Recency", "Frequency", "Monetary", "ProductDiversity", "AvgBasketUnits")
train_data <- add_transforms(train_data, all_vars)

# ------------------------------------------------------------
# 2. Fit CV-selected MARS & GAM models and plot on common scale
#    (Model fits reused from 04_mars_prediction.R & 05_gam_prediction.R;
#     partial-effect grid reused from 04_mars_prediction.R)
# ------------------------------------------------------------
compare_models <- function(feature_set, vars, mars_scale, mars_deg, mars_pen) {
  mars_sfx <- switch(mars_scale, raw = "_raw", sqrt = "_sqrt", log1p = "_log")

  # Final MARS fit (reused from 04_mars_prediction.R)
  set.seed(2026)
  mars_fit <- earth(
    formula = reformulate(paste0(vars, mars_sfx), response = "high_value"),
    data = train_data, glm = list(family = binomial(link = "logit")),
    pmethod = "backward", degree = mars_deg, penalty = mars_pen,
    nk = 21L, minspan = 20L, endspan = 20L
  )

  # Final GAM fit (reused from 05_gam_prediction.R; CV-selected scale = log1p)
  set.seed(2026)
  gam_fit <- gam(
    formula = as.formula(paste("high_value ~", paste0("s(", vars, "_log, k = 5)", collapse = " + "))),
    data = train_data, family = binomial(link = "logit"), method = "REML", select = TRUE
  )

  # Partial effects on common raw x-axis & probability y-axis (reused from 04_mars_prediction.R)
  medians_raw <- as.data.frame(lapply(train_data[vars], median, na.rm = TRUE))

  mars_lbl <- paste0("MARS (", mars_scale, ")")
  gam_lbl  <- "GAM (log1p)"

  plot_df <- bind_rows(lapply(vars, function(v) {
    grid_raw <- seq(quantile(train_data[[v]], 0.01, na.rm = TRUE),
                    quantile(train_data[[v]], 0.99, na.rm = TRUE), length.out = 150)
    nd <- medians_raw[rep(1, length(grid_raw)), , drop = FALSE]
    nd[[v]] <- grid_raw
    nd <- add_transforms(nd, vars)

    bind_rows(
      data.frame(Variable = v, Value = grid_raw, Model = mars_lbl,
                 Prob = as.numeric(predict(mars_fit, newdata = nd, type = "response"))),
      data.frame(Variable = v, Value = grid_raw, Model = gam_lbl,
                 Prob = as.numeric(predict(gam_fit, newdata = nd, type = "response")))
    )
  }))

  p <- ggplot(plot_df, aes(x = Value, y = Prob, color = Model)) +
    geom_line(linewidth = 1.1) +
    facet_wrap(~Variable, scales = "free_x") +
    scale_color_manual(values = setNames(c("#d95f02", "#2a78d6"), c(mars_lbl, gam_lbl))) +
    scale_y_continuous(limits = c(0, 1), labels = percent) +
    theme_minimal(base_size = 12) +
    theme(legend.position = "top", legend.title = element_blank(), panel.grid.minor = element_blank()) +
    labs(
      title = paste("MARS vs GAM (", feature_set, ") - Partial Effects on Common Raw Scale"),
      subtitle = "Both CV-selected models evaluated on identical customer profiles (other predictors at training medians)",
      x = "Raw predictor value (1st-99th percentile)",
      y = "Predicted probability of high-value"
    )

  out_file <- file.path(fig_dir, paste0("mars_vs_gam_partial_effects_", tolower(feature_set), ".png"))
  ggsave(out_file, p, width = 10, height = if (length(vars) == 3) 4.5 else 6.2, dpi = 300, bg = "white")
  cat("Saved:", out_file, "\n")
}

# Run for RFM and ERFM using exact CV-selected specs from MARS_test_metrics.csv & GAM_test_metrics.csv
compare_models("RFM",  c("Recency", "Frequency", "Monetary"), mars_scale = "sqrt", mars_deg = 2L, mars_pen = 2)
compare_models("ERFM", all_vars,                              mars_scale = "raw",  mars_deg = 1L, mars_pen = 3)
