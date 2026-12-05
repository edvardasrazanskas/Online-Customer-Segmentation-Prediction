
# ============================================================
# FINAL GAM MODELS: HIGH-VALUE CUSTOMER PREDICTION
# Traditional RFM vs Extended RFM
#
# Source data: data/final/customerModelData.rds
# Customer split: 80% training / 20% testing (seed = 123)
# Model selection: 5-fold stratified CV (seed = 456)
#
# Feature sets:
#   RFM  = Recency, Frequency, Monetary
#   ERFM = RFM + ProductDiversity + AvgBasketUnits
#
# Transformations:
#   Raw, square root, log1p
#
# ============================================================

library(dplyr)
library(tidyr)
library(ggplot2)
library(scales)
library(mgcv)
library(pROC)


# ------------------------------------------------------------
# 0. Resolve project paths and load shared model data
# ------------------------------------------------------------

project_root <- if (file.exists("data/final/customerModelData.rds")) "." else ".."

final_dir <- file.path(project_root, "data", "final")
output_dir <- file.path(project_root, "data", "output", "gam_prediction")
fig_base <- file.path(project_root, "figures", "gam_prediction")

# Create all output directories
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(file.path(fig_base, "RFM"), recursive = TRUE, showWarnings = FALSE)
dir.create(file.path(fig_base, "ERFM"), recursive = TRUE, showWarnings = FALSE)

model_data_file <- file.path(final_dir, "customerModelData.rds")

if (!file.exists(model_data_file)) {
  stop("Missing customerModelData.rds. Run code/data_analysis/02_rfm_preparation.R first.")
}

model_data <- readRDS(model_data_file) %>%
  mutate(CustomerID = as.character(CustomerID)) %>%
  filter(
    complete.cases(
      Recency, Frequency, Monetary,
      ProductDiversity, AvgBasketUnits, FutureNetRevenue
    )
  )

theme_set(
  theme_minimal(base_size = 12) +
    theme(
      plot.title = element_text(face = "bold", size = 13),
      plot.subtitle = element_text(color = "#52514e"),
      panel.grid.minor = element_blank()
    )
)

save_plot <- function(p, target_dir, filename, width = 8, height = 5) {
  ggsave(
    file.path(target_dir, filename),
    plot = p,
    width = width,
    height = height,
    dpi = 300,
    bg = "white"
  )
}

cat("\nDATASET INFORMATION\n")
cat("-------------------\n")
cat("Source:", model_data_file, "\n")
cat("Customers:", nrow(model_data), "\n")
cat("Observation period: December 2010 - August 2011\n")
cat("Future period: September 2011 - 9 December 2011\n")


# ------------------------------------------------------------
# 1. Split customers into training and testing sets (80/20)
# ------------------------------------------------------------

set.seed(123)

train_indices <- sample(
  seq_len(nrow(model_data)),
  size = floor(0.8 * nrow(model_data))
)

train_data <- model_data[train_indices, ]
test_data <- model_data[-train_indices, ]

cat("\nCUSTOMER SPLIT\n")
cat("--------------\n")
cat("Training customers:", nrow(train_data), "\n")
cat("Testing customers:", nrow(test_data), "\n")


# ------------------------------------------------------------
# 2. Define high-value customers using training data only
# ------------------------------------------------------------

high_value_threshold <- as.numeric(
  quantile(
    train_data$FutureNetRevenue,
    probs = 0.80,
    na.rm = TRUE
  )
)

train_data <- train_data %>%
  mutate(
    high_value = as.integer(
      FutureNetRevenue >= high_value_threshold
    )
  )

test_data <- test_data %>%
  mutate(
    high_value = as.integer(
      FutureNetRevenue >= high_value_threshold
    )
  )

cat("\nTARGET VARIABLE INFORMATION\n")
cat("---------------------------\n")
cat("Future revenue threshold:", round(high_value_threshold, 2), "\n")
cat("High-value customers in training:", sum(train_data$high_value), "\n")
cat("Non-high-value customers in training:",
    sum(train_data$high_value == 0), "\n")
cat("High-value customers in testing:", sum(test_data$high_value), "\n")
cat("Non-high-value customers in testing:",
    sum(test_data$high_value == 0), "\n")


# ------------------------------------------------------------
# 3. Transform agreed RFM and ERFM predictors
# ------------------------------------------------------------

signed_log1p <- function(x) sign(x) * log1p(abs(x))
signed_sqrt <- function(x) sign(x) * sqrt(abs(x))

features <- c(
  "Recency",
  "Frequency",
  "Monetary",
  "ProductDiversity",
  "AvgBasketUnits"
)

for (feature in features) {

  raw_col <- paste0(feature, "_raw")
  sqrt_col <- paste0(feature, "_sqrt")
  log_col <- paste0(feature, "_log")

  train_data[[raw_col]] <- train_data[[feature]]
  test_data[[raw_col]] <- test_data[[feature]]

  if (feature == "Monetary") {

    train_data[[sqrt_col]] <- signed_sqrt(train_data[[feature]])
    test_data[[sqrt_col]] <- signed_sqrt(test_data[[feature]])

    train_data[[log_col]] <- signed_log1p(train_data[[feature]])
    test_data[[log_col]] <- signed_log1p(test_data[[feature]])

  } else {

    train_data[[sqrt_col]] <- sqrt(train_data[[feature]])
    test_data[[sqrt_col]] <- sqrt(test_data[[feature]])

    train_data[[log_col]] <- log1p(train_data[[feature]])
    test_data[[log_col]] <- log1p(test_data[[feature]])
  }
}


# ------------------------------------------------------------
# 4. Define RFM and ERFM feature sets
# ------------------------------------------------------------

rfm_vars <- c(
  "Recency",
  "Frequency",
  "Monetary"
)

erfm_vars <- c(
  "Recency",
  "Frequency",
  "Monetary",
  "ProductDiversity",
  "AvgBasketUnits"
)


# ------------------------------------------------------------
# 5. Create shared stratified 5-fold CV indices
# ------------------------------------------------------------

set.seed(456)

n_folds <- 5
fold_id <- integer(nrow(train_data))

for (class_value in c(0, 1)) {

  idx <- which(train_data$high_value == class_value)

  fold_id[idx] <- sample(
    rep(1:n_folds, length.out = length(idx))
  )
}


# ------------------------------------------------------------
# 6. Build GAM formulas
# ------------------------------------------------------------

build_formula <- function(base_vars, scale_type) {

  suffix <- switch(
    scale_type,
    raw = "_raw",
    sqrt = "_sqrt",
    log1p = "_log"
  )

  transformed_vars <- paste0(base_vars, suffix)

  smooth_terms <- paste0(
    "s(", transformed_vars, ", k = 5)",
    collapse = " + "
  )

  as.formula(
    paste("high_value ~", smooth_terms)
  )
}


# ------------------------------------------------------------
# 7. Pipeline runner for a feature set (RFM or ERFM)
# ------------------------------------------------------------

run_gam_pipeline <- function(feature_set, base_vars, fig_dir) {

  cat("\n============================================================\n")
  cat("RUNNING GAM MODEL COMPARISON FOR:", feature_set, "\n")
  cat("============================================================\n")

  # Compare the same three transformations used in MARS.

  param_grid <- data.frame(
    scale_type = c("raw", "sqrt", "log1p"),
    stringsAsFactors = FALSE
  ) %>%
    mutate(
      Model = paste0(feature_set, "_", scale_type)
    )

  n_cands <- nrow(param_grid)

  cv_rows <- vector("list", n_cands)

  oof_mat <- matrix(
    NA_real_,
    nrow = nrow(train_data),
    ncol = n_cands,
    dimnames = list(NULL, param_grid$Model)
  )

  # Fit each GAM specification using the same CV folds.

  for (m in seq_len(n_cands)) {

    cand <- param_grid[m, ]

    cand_formula <- build_formula(
      base_vars,
      cand$scale_type
    )

    fold_auc <- numeric(n_folds)

    for (fold in seq_len(n_folds)) {

      fold_train <- train_data[fold_id != fold, ]
      fold_valid <- train_data[fold_id == fold, ]

      set.seed(1000 + m * 10 + fold)

      fit <- gam(
        formula = cand_formula,
        data = fold_train,
        family = binomial(link = "logit"),
        method = "REML",
        select = TRUE
      )

      preds <- as.numeric(
        predict(
          fit,
          newdata = fold_valid,
          type = "response"
        )
      )

      oof_mat[fold_id == fold, m] <- preds

      r <- roc(
        fold_valid$high_value,
        preds,
        levels = c(0, 1),
        direction = "<",
        quiet = TRUE
      )

      fold_auc[fold] <- as.numeric(auc(r))
    }

    cv_rows[[m]] <- data.frame(
      FeatureSet = feature_set,
      Model = cand$Model,
      Scale = cand$scale_type,
      Mean_AUC = mean(fold_auc),
      SD_AUC = sd(fold_auc)
    )
  }

  cv_df <- bind_rows(cv_rows) %>%
    arrange(desc(Mean_AUC))

  cat("\n--- 5-Fold CV Results (", feature_set, ") ---\n", sep = "")
  print(cv_df, row.names = FALSE)

  # Select the specification with the highest mean CV AUC.

  best_row <- cv_df[1, ]

  best_idx <- match(
    best_row$Model,
    param_grid$Model
  )

  best_formula <- build_formula(
    base_vars,
    best_row$Scale
  )

  # ----------------------------------------------------------
  # 8. Select classification threshold using OOF predictions
  # ----------------------------------------------------------

  oof_probs <- oof_mat[, best_idx]

  thresholds <- seq(0.10, 0.90, by = 0.01)

  thresh_df <- bind_rows(
    lapply(thresholds, function(th) {

      pred <- ifelse(oof_probs >= th, 1L, 0L)

      TN <- sum(train_data$high_value == 0 & pred == 0)
      FP <- sum(train_data$high_value == 0 & pred == 1)
      FN <- sum(train_data$high_value == 1 & pred == 0)
      TP <- sum(train_data$high_value == 1 & pred == 1)

      prec <- ifelse(
        TP + FP == 0,
        NA_real_,
        TP / (TP + FP)
      )

      rec <- ifelse(
        TP + FN == 0,
        NA_real_,
        TP / (TP + FN)
      )

      f1 <- ifelse(
        is.na(prec) || is.na(rec) || prec + rec == 0,
        NA_real_,
        2 * prec * rec / (prec + rec)
      )

      data.frame(
        Threshold = th,
        Precision = prec,
        Recall = rec,
        F1_score = f1
      )
    })
  )

  best_threshold <- thresh_df$Threshold[
    which.max(thresh_df$F1_score)
  ]

  cat("\nSELECTED MODEL AND THRESHOLD\n")
  cat("----------------------------\n")
  cat("Selected model:", best_row$Model, "\n")
  cat("Mean CV AUC:", round(best_row$Mean_AUC, 3), "\n")
  cat("CV AUC SD:", round(best_row$SD_AUC, 3), "\n")
  cat("Selected threshold:", best_threshold, "\n")
  cat(
    "Training OOF F1:",
    round(max(thresh_df$F1_score, na.rm = TRUE), 3),
    "\n"
  )


  # ----------------------------------------------------------
  # 9. Fit final GAM model on all training customers
  # ----------------------------------------------------------

  set.seed(2026)

  final_model <- gam(
    formula = best_formula,
    data = train_data,
    family = binomial(link = "logit"),
    method = "REML",
    select = TRUE
  )

  cat("\n--- FINAL GAM MODEL SUMMARY ---\n")
  print(summary(final_model))


  # ----------------------------------------------------------
  # 10. Model diagnostics and predictor significance
  # ----------------------------------------------------------

  smooth_summary <- as.data.frame(
    summary(final_model)$s.table
  )

  smooth_summary$Predictor <- rownames(smooth_summary)

  cat("\n--- GAM PREDICTOR SIGNIFICANCE ---\n")
  print(smooth_summary, row.names = FALSE)

  # Smooth term plots.

  png(
    file.path(fig_dir, "gam_smooth_terms.png"),
    width = 1200,
    height = 800,
    res = 130
  )

  plot(
    final_model,
    pages = 1,
    shade = TRUE,
    residuals = TRUE,
    pch = 16,
    cex = 0.3
  )

  dev.off()


  # ----------------------------------------------------------
  # 11. Predict and evaluate on test customers
  # ----------------------------------------------------------

  test_probs <- as.numeric(
    predict(
      final_model,
      newdata = test_data,
      type = "response"
    )
  )

  test_class <- ifelse(
    test_probs >= best_threshold,
    1L,
    0L
  )

  actual <- factor(
    test_data$high_value,
    levels = c(0, 1)
  )

  predicted <- factor(
    test_class,
    levels = c(0, 1)
  )

  cm <- table(
    Actual = actual,
    Predicted = predicted
  )

  TN <- as.numeric(cm["0", "0"])
  FP <- as.numeric(cm["0", "1"])
  FN <- as.numeric(cm["1", "0"])
  TP <- as.numeric(cm["1", "1"])

  accuracy <- (TP + TN) / sum(cm)

  precision <- ifelse(
    TP + FP == 0,
    NA_real_,
    TP / (TP + FP)
  )

  recall <- ifelse(
    TP + FN == 0,
    NA_real_,
    TP / (TP + FN)
  )

  specificity <- ifelse(
    TN + FP == 0,
    NA_real_,
    TN / (TN + FP)
  )

  f1_score <- ifelse(
    is.na(precision) || is.na(recall) || precision + recall == 0,
    NA_real_,
    2 * precision * recall / (precision + recall)
  )

  roc_obj <- roc(
    actual,
    test_probs,
    levels = c("0", "1"),
    direction = "<",
    quiet = TRUE
  )

  auc_val <- as.numeric(auc(roc_obj))

  cat("\n--- TEST PERFORMANCE (", feature_set, ") ---\n", sep = "")
  print(cm)

  cat(sprintf(
    "Threshold: %.2f | Accuracy: %.3f | Precision: %.3f | Recall: %.3f | Specificity: %.3f | F1: %.3f | AUC: %.3f\n",
    best_threshold,
    accuracy,
    precision,
    recall,
    specificity,
    f1_score,
    auc_val
  ))


  # ----------------------------------------------------------
  # 12. Save metrics and predictions
  # ----------------------------------------------------------

  metrics_df <- data.frame(
    Model = paste0("GAM_", feature_set),
    FeatureSet = feature_set,
    Specification = best_row$Model,
    Scale = best_row$Scale,
    CV_Mean_AUC = best_row$Mean_AUC,
    CV_SD_AUC = best_row$SD_AUC,
    Threshold = best_threshold,
    Accuracy = accuracy,
    Precision = precision,
    Recall = recall,
    Specificity = specificity,
    F1_score = f1_score,
    ROC_AUC = auc_val
  )

  preds_df <- test_data %>%
    select(CustomerID, FutureNetRevenue, high_value) %>%
    mutate(
      predicted_probability = test_probs,
      predicted_class = test_class
    )


  # ----------------------------------------------------------
  # 13. Figures
  # ----------------------------------------------------------

  # 1. Cross-validation AUC comparison.

  p_cv <- ggplot(
    cv_df,
    aes(x = reorder(Model, Mean_AUC), y = Mean_AUC)
  ) +
    geom_errorbar(
      aes(
        ymin = Mean_AUC - SD_AUC,
        ymax = Mean_AUC + SD_AUC
      ),
      width = 0.15,
      color = "#52514e"
    ) +
    geom_point(size = 3, color = "#2a78d6") +
    coord_flip() +
    labs(
      title = paste("GAM", feature_set, "- 5-Fold CV AUC"),
      subtitle = "Mean AUC +/- 1 SD on training customers",
      x = NULL,
      y = "ROC-AUC"
    )

  save_plot(
    p_cv,
    fig_dir,
    "gam_cv_auc_comparison.png"
  )


  # 2. Threshold optimization.

  thresh_long <- thresh_df %>%
    pivot_longer(
      cols = c(Precision, Recall, F1_score),
      names_to = "Metric",
      values_to = "Score"
    ) %>%
    mutate(
      Metric = recode(Metric, F1_score = "F1-score")
    )

  p_thresh <- ggplot(
    thresh_long,
    aes(x = Threshold, y = Score, color = Metric)
  ) +
    geom_line(linewidth = 0.9, na.rm = TRUE) +
    geom_vline(
      xintercept = best_threshold,
      linetype = "dashed",
      color = "#52514e"
    ) +
    scale_color_manual(
      values = c(
        Precision = "#2a78d6",
        Recall = "#d95f02",
        "F1-score" = "#1b9e77"
      )
    ) +
    labs(
      title = paste("GAM", feature_set, "- Threshold Selection"),
      subtitle = "Maximizing out-of-fold F1-score",
      x = "Probability threshold",
      y = "Score"
    )

  save_plot(
    p_thresh,
    fig_dir,
    "gam_threshold_optimization.png"
  )


  # 3. Test ROC curve.

  roc_df <- data.frame(
    FPR = 1 - roc_obj$specificities,
    TPR = roc_obj$sensitivities
  ) %>%
    arrange(FPR, TPR)

  p_roc <- ggplot(
    roc_df,
    aes(x = FPR, y = TPR)
  ) +
    geom_abline(
      slope = 1,
      intercept = 0,
      linetype = "dashed",
      color = "grey60"
    ) +
    geom_line(
      color = "#2a78d6",
      linewidth = 1.1
    ) +
    coord_equal() +
    labs(
      title = paste(
        "GAM", feature_set,
        "- Test ROC Curve (AUC =", round(auc_val, 3), ")"
      ),
      subtitle = paste("Evaluated on", nrow(test_data), "test customers"),
      x = "False Positive Rate (1 - Specificity)",
      y = "True Positive Rate (Sensitivity)"
    )

  save_plot(
    p_roc,
    fig_dir,
    "gam_roc_curve.png",
    width = 6.5,
    height = 6
  )


  # 4. Test confusion matrix.

  cm_df <- as.data.frame(cm) %>%
    mutate(
      Pct = 100 * Freq / sum(Freq),
      Label = sprintf("%d\n(%.1f%%)", Freq, Pct),
      Actual = factor(
        Actual,
        levels = c("1", "0"),
        labels = c("High-value (1)", "Non-high-value (0)")
      ),
      Predicted = factor(
        Predicted,
        levels = c("0", "1"),
        labels = c("Non-high-value (0)", "High-value (1)")
      )
    )

  p_cm <- ggplot(
    cm_df,
    aes(x = Predicted, y = Actual, fill = Freq)
  ) +
    geom_tile(color = "white", linewidth = 1) +
    geom_text(
      aes(label = Label),
      size = 4.5,
      fontface = "bold"
    ) +
    scale_fill_gradient(
      low = "#f7f7f7",
      high = "#2a78d6",
      guide = "none"
    ) +
    labs(
      title = paste("GAM", feature_set, "- Test Confusion Matrix"),
      subtitle = paste(
        "Threshold =", round(best_threshold, 2),
        "| F1 =", round(f1_score, 3),
        "| Accuracy =", percent(accuracy, accuracy = 0.1)
      ),
      x = "Predicted class",
      y = "Actual class"
    )

  save_plot(
    p_cm,
    fig_dir,
    "gam_confusion_matrix.png",
    width = 6.5,
    height = 5
  )


  # 5. Predicted probability distribution.

  prob_df <- preds_df %>%
    mutate(
      ActualClass = factor(
        high_value,
        levels = c(0, 1),
        labels = c("Non-high-value", "High-value")
      )
    )

  p_prob <- ggplot(
    prob_df,
    aes(x = predicted_probability, fill = ActualClass)
  ) +
    geom_density(alpha = 0.45, color = NA) +
    geom_vline(
      xintercept = best_threshold,
      linetype = "dashed",
      color = "#52514e"
    ) +
    scale_fill_manual(
      values = c(
        "Non-high-value" = "#a9c8ef",
        "High-value" = "#d95f02"
      )
    ) +
    scale_x_continuous(
      limits = c(0, 1),
      labels = percent
    ) +
    labs(
      title = paste("GAM", feature_set, "- Predicted Probabilities"),
      subtitle = "Separation of actual high-value vs non-high-value customers",
      x = "Predicted probability of high-value",
      y = "Density",
      fill = "Actual class"
    )

  save_plot(
    p_prob,
    fig_dir,
    "gam_predicted_probabilities.png"
  )


  # Return results for the final comparison.

  list(
    cv = cv_df,
    metrics = metrics_df,
    predictions = preds_df,
    model = final_model,
    significance = smooth_summary,
    threshold_results = thresh_df
  )
}


# ------------------------------------------------------------
# 14. Run Traditional RFM and Extended RFM GAM pipelines
# ------------------------------------------------------------

res_rfm <- run_gam_pipeline(
  "RFM",
  rfm_vars,
  file.path(fig_base, "RFM")
)

res_erfm <- run_gam_pipeline(
  "ERFM",
  erfm_vars,
  file.path(fig_base, "ERFM")
)


# ------------------------------------------------------------
# 15. Save combined CSV results
# ------------------------------------------------------------

all_cv <- bind_rows(
  res_rfm$cv,
  res_erfm$cv
)

all_metrics <- bind_rows(
  res_rfm$metrics,
  res_erfm$metrics
)

all_significance <- bind_rows(
  res_rfm$significance %>% mutate(FeatureSet = "RFM"),
  res_erfm$significance %>% mutate(FeatureSet = "ERFM")
)

write.csv(
  all_cv,
  file.path(output_dir, "GAM_cv_results.csv"),
  row.names = FALSE
)

write.csv(
  all_metrics,
  file.path(output_dir, "GAM_test_metrics.csv"),
  row.names = FALSE
)

write.csv(
  all_significance,
  file.path(output_dir, "GAM_predictor_significance.csv"),
  row.names = FALSE
)


# ------------------------------------------------------------
# 16. Final RFM vs ERFM comparison
# ------------------------------------------------------------

cat("\n============================================\n")
cat("FINAL GAM: RFM VS ERFM TEST COMPARISON\n")
cat("============================================\n")

print(
  all_metrics %>%
    select(
      FeatureSet,
      Specification,
      CV_Mean_AUC,
      Threshold,
      Accuracy,
      Precision,
      Recall,
      Specificity,
      F1_score,
      ROC_AUC
    ),
  row.names = FALSE
)

cat("\nSaved CSV results to:", output_dir, "\n")
cat("Saved RFM figures to:", file.path(fig_base, "RFM"), "\n")
cat("Saved ERFM figures to:", file.path(fig_base, "ERFM"), "\n")

cat("\nGAM analysis completed successfully.\n")
