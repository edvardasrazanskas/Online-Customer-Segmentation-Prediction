# ============================================================
# FINAL MARS MODELS: HIGH-VALUE CUSTOMER PREDICTION
# Traditional RFM vs Extended RFM
#
# Source data: data/final/customerModelData.rds
# Customer split: 80% training / 20% testing (seed = 123)
# Model selection: 5-fold stratified CV per feature set (seed = 456)
#
# Outputs:
#   data/output/mars_prediction/
#     MARS_cv_results.csv
#     MARS_test_metrics.csv
#     MARS_variable_importance.csv
#     MARS_RFM_test_predictions.csv
#     MARS_ERFM_test_predictions.csv
#   figures/mars_prediction/RFM/*.png
#   figures/mars_prediction/ERFM/*.png
# ============================================================

library(dplyr)
library(tidyr)
library(ggplot2)
library(scales)
library(earth)
library(pROC)

# ------------------------------------------------------------
# 0. Resolve project paths and load shared model data
# ------------------------------------------------------------

project_root <- if (file.exists("data/final/customerModelData.rds")) "." else ".."
final_dir  <- file.path(project_root, "data", "final")
output_dir <- file.path(project_root, "data", "output", "mars_prediction")
fig_base   <- file.path(project_root, "figures", "mars_prediction")

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(file.path(fig_base, "RFM"), recursive = TRUE, showWarnings = FALSE)
dir.create(file.path(fig_base, "ERFM"), recursive = TRUE, showWarnings = FALSE)

model_data_file <- file.path(final_dir, "customerModelData.rds")
if (!file.exists(model_data_file)) {
  stop("Missing data/final/customerModelData.rds. Run code/data_analysis/02_rfm_preparation.R first.")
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
  ggsave(file.path(target_dir, filename), plot = p, width = width, height = height,
         dpi = 300, bg = "white")
}

cat("\nDATASET INFORMATION\n")
cat("-------------------\n")
cat("Source:", model_data_file, "\n")
cat("Customers:", nrow(model_data), "\n")

# ------------------------------------------------------------
# 1. Split customers into training and testing sets (80/20)
# ------------------------------------------------------------

set.seed(123)
train_indices <- sample(seq_len(nrow(model_data)), size = floor(0.8 * nrow(model_data)))

train_data <- model_data[train_indices, ]
test_data  <- model_data[-train_indices, ]

high_value_threshold <- as.numeric(
  quantile(train_data$FutureNetRevenue, probs = 0.80, na.rm = TRUE)
)

train_data <- train_data %>%
  mutate(high_value = as.integer(FutureNetRevenue >= high_value_threshold))
test_data <- test_data %>%
  mutate(high_value = as.integer(FutureNetRevenue >= high_value_threshold))

cat("\nCUSTOMER SPLIT & TARGET\n")
cat("-----------------------\n")
cat("Training customers:", nrow(train_data),
    "| High-value:", sum(train_data$high_value), "\n")
cat("Testing customers: ", nrow(test_data),
    "| High-value:", sum(test_data$high_value), "\n")
cat("Future revenue threshold:", round(high_value_threshold, 2), "\n")

# ------------------------------------------------------------
# 2. Transform agreed RFM & ERFM predictors (raw, sqrt, log1p)
# ------------------------------------------------------------

signed_log1p <- function(x) sign(x) * log1p(abs(x))
signed_sqrt  <- function(x) sign(x) * sqrt(abs(x))

features <- c("Recency", "Frequency", "Monetary", "ProductDiversity", "AvgBasketUnits")
for (feature in features) {
  raw_col  <- paste0(feature, "_raw")
  sqrt_col <- paste0(feature, "_sqrt")
  log_col  <- paste0(feature, "_log")

  train_data[[raw_col]] <- train_data[[feature]]
  test_data[[raw_col]]  <- test_data[[feature]]

  if (feature == "Monetary") {
    train_data[[sqrt_col]] <- signed_sqrt(train_data[[feature]])
    test_data[[sqrt_col]]  <- signed_sqrt(test_data[[feature]])
    train_data[[log_col]]  <- signed_log1p(train_data[[feature]])
    test_data[[log_col]]   <- signed_log1p(test_data[[feature]])
  } else {
    train_data[[sqrt_col]] <- sqrt(train_data[[feature]])
    test_data[[sqrt_col]]  <- sqrt(test_data[[feature]])
    train_data[[log_col]]  <- log1p(train_data[[feature]])
    test_data[[log_col]]   <- log1p(test_data[[feature]])
  }
}

# ------------------------------------------------------------
# 3. Shared stratified 5-fold CV indices
# ------------------------------------------------------------

set.seed(456)
n_folds <- 5
fold_id <- integer(nrow(train_data))
for (class_value in c(0, 1)) {
  idx <- which(train_data$high_value == class_value)
  fold_id[idx] <- sample(rep(1:n_folds, length.out = length(idx)))
}

# ------------------------------------------------------------
# 4. Pipeline runner for a feature set (RFM or ERFM)
# ------------------------------------------------------------

build_formula <- function(base_vars, scale_type) {
  suffix <- switch(scale_type, raw = "_raw", sqrt = "_sqrt", log1p = "_log")
  reformulate(paste0(base_vars, suffix), response = "high_value")
}

run_mars_pipeline <- function(feature_set, base_vars, fig_dir, accent_color) {
  cat("\n============================================================\n")
  cat("RUNNING MARS HYPERPARAMETER MATRIX FOR:", feature_set, "\n")
  cat("============================================================\n")

  # Focused hyperparameter matrix: scale x pmethod x degree x penalty
  # (fixed nk = 21 and minspan = endspan = 20 based on prior tuning)
  param_grid <- expand.grid(
    scale_type = c("raw", "sqrt", "log1p"),
    pmethod = c("backward", "cv"),
    degree = c(1L, 2L),
    penalty = c(2, 3),
    stringsAsFactors = FALSE
  ) %>%
    mutate(
      Model = paste0(
        feature_set, "_", scale_type, "_", pmethod,
        "_d", degree, "_p", penalty
      )
    )

  n_cands <- nrow(param_grid)
  cv_rows <- vector("list", n_cands)
  oof_mat <- matrix(
    NA_real_,
    nrow = nrow(train_data),
    ncol = n_cands,
    dimnames = list(NULL, param_grid$Model)
  )

  for (m in seq_len(n_cands)) {
    cand <- param_grid[m, ]
    cand_formula <- build_formula(base_vars, cand$scale_type)
    fold_auc <- numeric(n_folds)

    for (fold in seq_len(n_folds)) {
      fold_train <- train_data[fold_id != fold, ]
      fold_valid <- train_data[fold_id == fold, ]

      earth_args <- list(
        formula = cand_formula,
        data = fold_train,
        glm = list(family = binomial(link = "logit")),
        pmethod = cand$pmethod,
        degree = cand$degree,
        penalty = cand$penalty,
        nk = 21L,
        minspan = 20L,
        endspan = 20L
      )
      if (cand$pmethod == "cv") {
        earth_args$nfold <- 5L
      }

      set.seed(1000 + m * 10 + fold)
      fit <- do.call(earth, earth_args)

      preds <- as.numeric(predict(fit, newdata = fold_valid, type = "response"))
      oof_mat[fold_id == fold, m] <- preds

      r <- roc(fold_valid$high_value, preds, levels = c(0, 1), direction = "<", quiet = TRUE)
      fold_auc[fold] <- as.numeric(auc(r))
    }

    cv_rows[[m]] <- data.frame(
      FeatureSet = feature_set,
      Model = cand$Model,
      Scale = cand$scale_type,
      Pmethod = cand$pmethod,
      Degree = cand$degree,
      Penalty = cand$penalty,
      Mean_AUC = mean(fold_auc),
      SD_AUC = sd(fold_auc),
      stringsAsFactors = FALSE
    )
  }

  cv_df <- bind_rows(cv_rows) %>% arrange(desc(Mean_AUC))
  cat("\n--- 5-Fold CV Hyperparameter Matrix (", feature_set, ", top 10) ---\n", sep = "")
  print(head(cv_df, 10), row.names = FALSE)

  best_row <- cv_df[1, ]
  best_idx <- match(best_row$Model, param_grid$Model)
  best_formula <- build_formula(base_vars, best_row$Scale)

  # Threshold optimization on OOF predictions
  oof_probs <- oof_mat[, best_idx]
  thresholds <- seq(0.10, 0.90, by = 0.01)

  thresh_df <- bind_rows(lapply(thresholds, function(th) {
    pred <- ifelse(oof_probs >= th, 1L, 0L)
    TN <- sum(train_data$high_value == 0 & pred == 0)
    FP <- sum(train_data$high_value == 0 & pred == 1)
    FN <- sum(train_data$high_value == 1 & pred == 0)
    TP <- sum(train_data$high_value == 1 & pred == 1)
    prec <- ifelse(TP + FP == 0, NA_real_, TP / (TP + FP))
    rec  <- ifelse(TP + FN == 0, NA_real_, TP / (TP + FN))
    f1   <- ifelse(is.na(prec) || is.na(rec) || prec + rec == 0, NA_real_,
                   2 * prec * rec / (prec + rec))
    data.frame(Threshold = th, Precision = prec, Recall = rec, F1_score = f1)
  }))

  best_threshold <- thresh_df$Threshold[which.max(thresh_df$F1_score)]

  # Fit final MARS model on all training data
  final_args <- list(
    formula = best_formula,
    data = train_data,
    glm = list(family = binomial(link = "logit")),
    pmethod = best_row$Pmethod,
    degree = best_row$Degree,
    penalty = best_row$Penalty,
    nk = 21L,
    minspan = 20L,
    endspan = 20L
  )
  if (best_row$Pmethod == "cv") {
    final_args$nfold <- 5L
  }
  set.seed(2026)
  final_model <- do.call(earth, final_args)

  cat("\n--- Final Model Summary (", best_row$Model, ") ---\n", sep = "")
  print(summary(final_model))

  imp_mat <- evimp(final_model)
  cat("\n--- Variable Importance (", feature_set, ") ---\n", sep = "")
  print(imp_mat)

  imp_df <- data.frame(
    FeatureSet = feature_set,
    Specification = best_row$Model,
    Variable = rownames(imp_mat),
    nsubsets = as.numeric(imp_mat[, "nsubsets"]),
    gcv = as.numeric(imp_mat[, "gcv"]),
    rss = as.numeric(imp_mat[, "rss"]),
    stringsAsFactors = FALSE
  )

  # Predict & evaluate on test set
  test_probs <- as.numeric(predict(final_model, newdata = test_data, type = "response"))
  test_class <- ifelse(test_probs >= best_threshold, 1L, 0L)

  actual <- factor(test_data$high_value, levels = c(0, 1))
  predicted <- factor(test_class, levels = c(0, 1))
  cm <- table(Actual = actual, Predicted = predicted)

  TN <- as.numeric(cm["0", "0"])
  FP <- as.numeric(cm["0", "1"])
  FN <- as.numeric(cm["1", "0"])
  TP <- as.numeric(cm["1", "1"])

  accuracy    <- (TP + TN) / sum(cm)
  precision   <- ifelse(TP + FP == 0, NA_real_, TP / (TP + FP))
  recall      <- ifelse(TP + FN == 0, NA_real_, TP / (TP + FN))
  specificity <- ifelse(TN + FP == 0, NA_real_, TN / (TN + FP))
  f1_score    <- ifelse(is.na(precision) || is.na(recall) || precision + recall == 0,
                        NA_real_, 2 * precision * recall / (precision + recall))

  roc_obj <- roc(actual, test_probs, levels = c("0", "1"), direction = "<", quiet = TRUE)
  auc_val <- as.numeric(auc(roc_obj))

  cat("\n--- Test Performance (", feature_set, ") ---\n", sep = "")
  print(cm)
  cat(sprintf(
    "Threshold: %.2f | Accuracy: %.3f | Precision: %.3f | Recall: %.3f | Specificity: %.3f | F1: %.3f | AUC: %.3f\n",
    best_threshold, accuracy, precision, recall, specificity, f1_score, auc_val
  ))

  metrics_df <- data.frame(
    Model = paste0("MARS_", feature_set),
    FeatureSet = feature_set,
    Specification = best_row$Model,
    Scale = best_row$Scale,
    Pmethod = best_row$Pmethod,
    Degree = best_row$Degree,
    Penalty = best_row$Penalty,
    CV_Mean_AUC = best_row$Mean_AUC,
    Threshold = best_threshold,
    Accuracy = accuracy,
    Precision = precision,
    Recall = recall,
    Specificity = specificity,
    F1_score = f1_score,
    ROC_AUC = auc_val,
    stringsAsFactors = FALSE
  )

  preds_df <- test_data %>%
    select(CustomerID, FutureNetRevenue, high_value) %>%
    mutate(
      predicted_probability = test_probs,
      predicted_class = test_class
    )

  # ----------------------------------------------------------
  # Plots for this feature set -> figures/mars_prediction/<FeatureSet>/
  # ----------------------------------------------------------

  # 1. Variable importance
  p_imp <- ggplot(imp_df, aes(x = reorder(Variable, gcv), y = gcv)) +
    geom_col(fill = accent_color, width = 0.65) +
    coord_flip() +
    labs(
      title = paste("MARS", feature_set, "- Variable Importance (GCV)"),
      subtitle = paste("Selected:", best_row$Model),
      x = NULL, y = "GCV Importance (0-100 scale)"
    )
  save_plot(p_imp, fig_dir, "mars_variable_importance.png", width = 8, height = 4.5)

  # 3. Partial effects (hinge splines for continuous predictors)
  all_model_vars <- all.vars(best_formula)[-1]
  cont_vars <- setdiff(all_model_vars, "IsUK")
  medians_row <- as.data.frame(lapply(train_data[all_model_vars], median, na.rm = TRUE))

  partial_df <- bind_rows(lapply(cont_vars, function(v) {
    grid_vals <- seq(
      quantile(train_data[[v]], 0.01, na.rm = TRUE),
      quantile(train_data[[v]], 0.99, na.rm = TRUE),
      length.out = 100
    )
    nd <- medians_row[rep(1, length(grid_vals)), , drop = FALSE]
    nd[[v]] <- grid_vals
    data.frame(
      Variable = v,
      Value = grid_vals,
      PredictedProb = as.numeric(predict(final_model, newdata = nd, type = "response")),
      stringsAsFactors = FALSE
    )
  }))

  p_partial <- ggplot(partial_df, aes(x = Value, y = PredictedProb)) +
    geom_line(color = accent_color, linewidth = 1) +
    facet_wrap(~Variable, scales = "free_x") +
    scale_y_continuous(limits = c(0, 1), labels = percent) +
    labs(
      title = paste("MARS", feature_set, "- Partial Effect Curves (Hinge Splines)"),
      subtitle = paste("Scale:", best_row$Scale, "| Other predictors held at training medians"),
      x = paste0("Predictor value (", best_row$Scale, " scale)"),
      y = "Predicted probability"
    )
  save_plot(p_partial, fig_dir, "mars_partial_effects.png", width = 10, height = 6)

  # 3. Test ROC curve
  roc_df <- data.frame(
    FPR = 1 - roc_obj$specificities,
    TPR = roc_obj$sensitivities
  ) %>% arrange(FPR, TPR)

  p_roc <- ggplot(roc_df, aes(x = FPR, y = TPR)) +
    geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "grey60") +
    geom_line(color = accent_color, linewidth = 1.1) +
    coord_equal() +
    labs(
      title = paste("MARS", feature_set, "- Test ROC Curve (AUC =", round(auc_val, 3), ")"),
      subtitle = paste("Evaluated on", nrow(test_data), "test customers"),
      x = "False Positive Rate (1 - Specificity)",
      y = "True Positive Rate (Sensitivity)"
    )
  save_plot(p_roc, fig_dir, "mars_roc_curve.png", width = 6.5, height = 6)

  # 6. Confusion matrix heatmap
  cm_df <- as.data.frame(cm) %>%
    mutate(
      Pct = 100 * Freq / sum(Freq),
      Label = sprintf("%d\n(%.1f%%)", Freq, Pct),
      Actual = factor(Actual, levels = c("1", "0"),
                      labels = c("High-value (1)", "Non-high-value (0)")),
      Predicted = factor(Predicted, levels = c("0", "1"),
                         labels = c("Non-high-value (0)", "High-value (1)"))
    )

  p_cm <- ggplot(cm_df, aes(x = Predicted, y = Actual, fill = Freq)) +
    geom_tile(color = "white", linewidth = 1) +
    geom_text(aes(label = Label), size = 4.5, fontface = "bold") +
    scale_fill_gradient(low = "#f7f7f7", high = accent_color, guide = "none") +
    labs(
      title = paste("MARS", feature_set, "- Test Confusion Matrix"),
      subtitle = paste("Threshold =", round(best_threshold, 2),
                       "| F1 =", round(f1_score, 3),
                       "| Accuracy =", percent(accuracy, accuracy = 0.1)),
      x = "Predicted class", y = "Actual class"
    )
  save_plot(p_cm, fig_dir, "mars_confusion_matrix.png", width = 6.5, height = 5)

  # 7. Predicted probabilities density
  prob_df <- preds_df %>%
    mutate(ActualClass = factor(high_value, levels = c(0, 1),
                                labels = c("Non-high-value", "High-value")))

  p_prob <- ggplot(prob_df, aes(x = predicted_probability, fill = ActualClass)) +
    geom_density(alpha = 0.45, color = NA) +
    geom_vline(xintercept = best_threshold, linetype = "dashed", color = "#52514e") +
    annotate("text", x = best_threshold + 0.02, y = Inf, vjust = 1.5, hjust = 0,
             label = paste("Threshold =", round(best_threshold, 2)),
             size = 3.5, color = "#52514e") +
    scale_fill_manual(values = c("Non-high-value" = "#a9c8ef", "High-value" = "#d95f02")) +
    scale_x_continuous(limits = c(0, 1), labels = percent) +
    labs(
      title = paste("MARS", feature_set, "- Predicted Probabilities (Test)"),
      subtitle = "Separation of actual high-value vs non-high-value customers",
      x = "Predicted probability of high-value", y = "Density", fill = "Actual class"
    )
  save_plot(p_prob, fig_dir, "mars_predicted_probabilities.png")

  list(
    cv = cv_df,
    metrics = metrics_df,
    importance = imp_df,
    predictions = preds_df
  )
}

# ------------------------------------------------------------
# 5. Run both Traditional RFM and Extended RFM pipelines
# ------------------------------------------------------------

rfm_vars  <- c("Recency", "Frequency", "Monetary")
erfm_vars <- c("Recency", "Frequency", "Monetary", "ProductDiversity", "AvgBasketUnits")

res_rfm  <- run_mars_pipeline("RFM",  rfm_vars,  file.path(fig_base, "RFM"),  "#2a78d6")
res_erfm <- run_mars_pipeline("ERFM", erfm_vars, file.path(fig_base, "ERFM"), "#d95f02")

# ------------------------------------------------------------
# 6. Save combined CSV results
# ------------------------------------------------------------

all_cv <- bind_rows(res_rfm$cv, res_erfm$cv)
all_metrics <- bind_rows(res_rfm$metrics, res_erfm$metrics)
all_importance <- bind_rows(res_rfm$importance, res_erfm$importance)

write.csv(all_cv,         file.path(output_dir, "MARS_cv_results.csv"), row.names = FALSE)
write.csv(all_metrics,    file.path(output_dir, "MARS_test_metrics.csv"), row.names = FALSE)
write.csv(all_importance, file.path(output_dir, "MARS_variable_importance.csv"), row.names = FALSE)

cat("\n=== RFM vs ERFM TEST SUMMARY ===\n")
print(all_metrics %>% select(FeatureSet, Specification, CV_Mean_AUC, Threshold, Accuracy, Precision, Recall, F1_score, ROC_AUC), row.names = FALSE)
cat("\nSaved CSVs to:", output_dir, "\n")
cat("Saved RFM figures to: ", file.path(fig_base, "RFM"), "\n")
cat("Saved ERFM figures to:", file.path(fig_base, "ERFM"), "\n")
