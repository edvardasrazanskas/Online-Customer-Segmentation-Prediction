# ================================================================
# ONLINE RETAIL: CUSTOMER CLUSTERING
# Traditional RFM vs Extended RFM | K-Means vs Ward.D2
# Run after 01_cleaning_and_eda.R and 02_rfm_preparation.R.
# Clusters are fitted on the observation period ONLY (Dec 2010-Aug 2011).
# The future high-value label is used ONLY to evaluate the segments
# afterwards (external validation), never to build them.
# ================================================================

library(tidyverse)
library(cluster)

# 1. LOAD THE PREPARED FEATURES -----------------------------------
# Works from project root or code/, via source() or Rscript.
root <- if (file.exists("data/final/observationRFM.rds")) "." else ".."
final_dir <- file.path(root, "data/final")
output_dir <- file.path(root, "data/output/rfm_clustering")
fig_dir <- file.path(root, "figures/rfm_clustering")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)

rfm <- readRDS(file.path(final_dir, "observationRFM.rds"))
customers <- readRDS(file.path(final_dir, "observationERFM.rds"))
model_data <- readRDS(file.path(final_dir, "customerModelData.rds"))

# Future high-value label, rebuilt EXACTLY as in MARS_prediction.R:
# seed 123, 80/20 customer split, threshold = top 20% of TRAINING
# future net revenue. Used only to evaluate segments, never to fit them.
set.seed(123)
train_idx <- sample(seq_len(nrow(model_data)), size = floor(0.8 * nrow(model_data)))
high_value_threshold <- as.numeric(
  quantile(model_data$FutureNetRevenue[train_idx], probs = 0.80))
split <- tibble(
  CustomerID = model_data$CustomerID,
  Split = if_else(seq_len(nrow(model_data)) %in% train_idx, "train", "test"),
  FutureNetRevenue = model_data$FutureNetRevenue,
  HighValue = as.integer(model_data$FutureNetRevenue >= high_value_threshold))

rfm <- rfm[match(customers$CustomerID, rfm$CustomerID), ]
split <- split[match(customers$CustomerID, split$CustomerID), ]
rfm_vars <- c("Recency", "Frequency", "Monetary")
ext_vars <- c(rfm_vars, "ProductDiversity", "AvgBasketUnits")
if (anyNA(rfm$CustomerID) || anyNA(split$CustomerID) ||
    anyDuplicated(customers$CustomerID) ||
    !identical(as.character(rfm$CustomerID), as.character(customers$CustomerID)) ||
    !isTRUE(all.equal(as.data.frame(rfm[rfm_vars]),
                      as.data.frame(customers[rfm_vars]), check.attributes = FALSE)) ||
    any(!is.finite(as.matrix(customers[ext_vars])))) {
  stop("Invalid or inconsistent RFM files. Re-run rfm_prep_new.R.")
}
high_value <- split$HighValue
is_test <- split$Split == "test"
cat("\nCustomers:", nrow(customers),
    "| Negative historical Monetary:", sum(customers$Monetary < 0),
    "\nHigh-value threshold (train top 20%): £", round(high_value_threshold, 2),
    "| High-value: train", sum(high_value[!is_test]),
    "| test", sum(high_value[is_test]), "\n")

# 2. FEATURE EXPLORATION -----------------------------------------
# Country is for interpretation, NOT a clustering variable.
# Skewness as defined in the lecture: sum((x - mean)^3) / ((n - 1) * s^3).
signed_log <- function(z) sign(z) * log1p(abs(z))
skewness <- function(z) sum((z - mean(z))^3) / ((length(z) - 1) * sd(z)^3)
feature_summary <- tibble(
  Feature = ext_vars,
  Median = sapply(customers[ext_vars], median),
  Mean = sapply(customers[ext_vars], mean),
  Min = sapply(customers[ext_vars], min),
  Max = sapply(customers[ext_vars], max),
  SkewRaw = sapply(customers[ext_vars], skewness),
  SkewSignedLog = sapply(customers[ext_vars], function(z) skewness(signed_log(z)))
)
correlations <- cor(customers[ext_vars], method = "spearman")
cat("\n=== FEATURE SUMMARY (skewness before/after signed log) ===\n")
print(feature_summary %>% mutate(across(where(is.numeric), ~round(.x, 2))))
cat("\n=== SPEARMAN CORRELATIONS ===\n")
print(round(correlations, 2))
# This describes historical concentration, NOT the future high-value label.
top_n <- floor(0.20 * nrow(customers))
top_share <- 100 * sum(sort(customers$Monetary, decreasing = TRUE)[1:top_n]) /
  sum(customers$Monetary)
cat("Top 20% of customers by historical Monetary account for",
    round(top_share, 1), "% of historical net revenue.\n")

# 3. TRANSFORM + STANDARDIZE -------------------------------------
# Raw retail amounts are very skewed. Signed log also handles the
# four customers with negative historical net Monetary.
prepare <- function(vars) {
  x <- scale(as.data.frame(lapply(customers[vars], signed_log)))
  if (any(!is.finite(x))) stop("Invalid values after scaling.")
  x
}
rfm_data <- prepare(rfm_vars)
ext_data <- prepare(ext_vars)
k_values <- 2:5

# 4. CLUSTERING TENDENCY (HOPKINS STATISTIC) ----------------------
# Lecture formula: H = sum(z) / (sum(x) + sum(z)), where x are nearest-
# neighbour distances of sampled customers and z those of uniform points
# drawn in the same bounding box. H near 0.5 = uniform data.
# Caveat: H only tests "not uniform". A single skewed blob with NO
# clusters also scores high, so we compare with a Gaussian reference
# (one blob with the same covariance matrix).
nearest_distance <- function(points, data, exclude = NULL) {
  d2 <- outer(rowSums(points^2), rowSums(data^2), "+") -
    2 * points %*% t(data)
  if (!is.null(exclude)) d2[cbind(seq_along(exclude), exclude)] <- Inf
  sqrt(pmax(apply(d2, 1, min), 0))
}
hopkins_stat <- function(x) {
  m <- floor(0.1 * nrow(x))
  idx <- sample.int(nrow(x), m)
  lo <- apply(x, 2, min)
  hi <- apply(x, 2, max)
  uniform <- sapply(seq_len(ncol(x)), function(j) runif(m, lo[j], hi[j]))
  w <- nearest_distance(x[idx, , drop = FALSE], x, exclude = idx)
  z <- nearest_distance(uniform, x)
  sum(z) / (sum(w) + sum(z))
}
n_hopkins <- 20
hopkins <- map_dfr(c("Traditional RFM", "Extended RFM"), function(name) {
  x <- if (name == "Traditional RFM") rfm_data else ext_data
  set.seed(77)
  real <- replicate(n_hopkins, hopkins_stat(x))
  reference <- replicate(n_hopkins, {
    blob <- matrix(rnorm(nrow(x) * ncol(x)), ncol = ncol(x)) %*% chol(cov(x))
    hopkins_stat(blob)
  })
  tibble(Features = name, Hopkins = mean(real), HopkinsSD = sd(real),
         GaussianReference = mean(reference), ReferenceSD = sd(reference))
})
cat("\n=== CLUSTERING TENDENCY (Hopkins, mean of", n_hopkins, "samples) ===\n")
print(hopkins %>% mutate(across(where(is.numeric), ~round(.x, 3))))

# 5. FIT K-MEANS AND WARD; EVALUATE CLUSTER QUALITY ---------------
# Silhouette: higher is better. Davies-Bouldin: lower is better.
# Calinski-Harabasz: higher is better. Compare scores cautiously
# across RFM (3 features) and ERFM (5 features): spaces differ.
cluster_metrics <- function(x, groups, distances) {
  groups <- as.integer(factor(groups))
  idx <- split(seq_len(nrow(x)), groups)
  centres <- t(vapply(idx, function(i) colMeans(x[i, , drop = FALSE]),
                      numeric(ncol(x))))
  sil <- cluster::silhouette(groups, distances)[, "sil_width"]
  scatter <- vapply(seq_along(idx), function(j) {
    diff <- sweep(x[idx[[j]], , drop = FALSE], 2, centres[j, ], "-")
    mean(sqrt(rowSums(diff^2)))
  }, numeric(1))
  centre_dist <- as.matrix(dist(centres))
  db_ratios <- outer(scatter, scatter, "+") / centre_dist
  diag(db_ratios) <- -Inf
  within_ss <- sum(vapply(seq_along(idx), function(j) {
    diff <- sweep(x[idx[[j]], , drop = FALSE], 2, centres[j, ], "-")
    sum(diff^2)
  }, numeric(1)))
  total_ss <- sum(sweep(x, 2, colMeans(x), "-")^2)
  k <- length(idx)
  c(Silhouette = mean(sil), NegativePct = 100 * mean(sil < 0),
    DaviesBouldin = mean(apply(db_ratios, 1, max)),
    CalinskiHarabasz = ((total_ss - within_ss) / (k - 1)) /
      (within_ss / (nrow(x) - k)),
    SmallestCluster = min(lengths(idx)))
}

fit_models <- function(x, name) {
  d <- dist(x)
  tree <- hclust(d, method = "ward.D2")
  fits <- list(kmeans = list(), ward = list())
  scores <- list()
  for (k in k_values) {
    set.seed(100 + k)
    km <- kmeans(x, centers = k, nstart = 20,
                 iter.max = 200, algorithm = "Lloyd")$cluster
    wd <- cutree(tree, k = k)
    fits$kmeans[[as.character(k)]] <- km
    fits$ward[[as.character(k)]] <- wd
    for (method in c("K-Means", "Ward")) {
      groups <- if (method == "K-Means") km else wd
      values <- cluster_metrics(x, groups, d)
      scores[[length(scores) + 1]] <- tibble(
        Features = name, Method = method, k = k,
        Silhouette = unname(values["Silhouette"]),
        NegativePct = unname(values["NegativePct"]),
        DaviesBouldin = unname(values["DaviesBouldin"]),
        CalinskiHarabasz = unname(values["CalinskiHarabasz"]),
        SmallestCluster = unname(values["SmallestCluster"]))
    }
  }
  fits$scores <- bind_rows(scores)
  fits
}

rfm_results <- fit_models(rfm_data, "Traditional RFM")
ext_results <- fit_models(ext_data, "Extended RFM")
metrics <- bind_rows(rfm_results$scores, ext_results$scores)
cat("\n=== CLUSTER QUALITY ===\n")
print(metrics %>% mutate(across(where(is.numeric), ~round(.x, 3))), n = Inf)

# 6. SUBSAMPLE STABILITY (ADJUSTED RAND INDEX) --------------------
# Refit on 80% of customers, 20 times. Compare to the full-data
# partition for those SAME customers. This is not time stability.
adjusted_rand <- function(a, b) {
  tab <- table(a, b)
  pairs <- function(z) z * (z - 1) / 2
  observed <- sum(pairs(tab))
  expected <- sum(pairs(rowSums(tab))) * sum(pairs(colSums(tab))) /
    pairs(sum(tab))
  denom <- (sum(pairs(rowSums(tab))) + sum(pairs(colSums(tab)))) / 2 - expected
  if (abs(denom) < 1e-12) return(NA_real_)
  (observed - expected) / denom
}

n_repeats <- 20
stability <- function(x, full, name) {
  set.seed(2026)
  samples <- replicate(n_repeats, sample.int(nrow(x), floor(0.8 * nrow(x))),
                       simplify = FALSE)
  rows <- list()
  for (b in seq_along(samples)) {
    idx <- samples[[b]]
    sub <- x[idx, , drop = FALSE]
    tree <- hclust(dist(sub), method = "ward.D2")
    for (k in k_values) {
      set.seed(10000 + b * 100 + k)
      km <- kmeans(sub, centers = k, nstart = 20,
                   iter.max = 200, algorithm = "Lloyd")$cluster
      wd <- cutree(tree, k = k)
      for (method in c("K-Means", "Ward")) {
        original <- if (method == "K-Means") full$kmeans else full$ward
        fitted <- if (method == "K-Means") km else wd
        rows[[length(rows) + 1]] <- tibble(
          Features = name, Method = method, k = k, Repetition = b,
          ARI = adjusted_rand(original[[as.character(k)]][idx], fitted))
      }
    }
  }
  bind_rows(rows)
}

cat("\nCalculating stability (20 subsamples per feature set)...\n")
stability_raw <- bind_rows(
  stability(rfm_data, rfm_results, "Traditional RFM"),
  stability(ext_data, ext_results, "Extended RFM"))
stability_summary <- stability_raw %>%
  group_by(Features, Method, k) %>%
  summarise(MeanARI = mean(ARI, na.rm = TRUE),
            SDARI = sd(ARI, na.rm = TRUE), .groups = "drop")
cat("\n=== CLUSTER STABILITY ===\n")
print(stability_summary %>% mutate(across(c(MeanARI, SDARI), ~round(.x, 3))),
      n = Inf)

# 7. INTERPRET k=2 AND k=3 IN ORIGINAL UNITS ----------------------
# Spend labels use HISTORICAL Monetary, not future high-value status.
spend_labels <- function(groups) {
  ordered <- names(sort(tapply(customers$Monetary, groups, median),
                        decreasing = TRUE))
  labels <- if (length(ordered) == 2) {
    c("Higher spend", "Lower spend")
  } else if (length(ordered) == 3) {
    c("High spend", "Medium spend", "Low spend")
  } else stop("Labels are only defined for k=2 or k=3.")
  unname(setNames(labels, ordered)[as.character(groups)])
}

profile <- function(groups, name, method, k) {
  customers %>%
    mutate(Cluster = as.character(groups), Segment = spend_labels(groups),
           HighValue = high_value) %>%
    group_by(Cluster, Segment) %>%
    summarise(Customers = n(),
              CustomerSharePct = 100 * n() / nrow(customers),
              NetRevenueSharePct = 100 * sum(Monetary) / sum(customers$Monetary),
              FutureHighValuePct = 100 * mean(HighValue),
              ShareOfAllHighValuePct = 100 * sum(HighValue) / sum(high_value),
              OneOrderPct = 100 * mean(Frequency == 1),
              UKSharePct = 100 * mean(Country == "United Kingdom", na.rm = TRUE),
              across(all_of(ext_vars), median), .groups = "drop") %>%
    mutate(Features = name, Method = method, k = k) %>%
    select(Features, Method, k, Cluster, Segment, everything()) %>%
    arrange(desc(Monetary))
}

profiles <- list()
for (name in c("Traditional RFM", "Extended RFM")) {
  fit <- if (name == "Traditional RFM") rfm_results else ext_results
  for (method in c("K-Means", "Ward")) {
    groups <- if (method == "K-Means") fit$kmeans else fit$ward
    for (k in c(2, 3)) {
      profiles[[length(profiles) + 1]] <- profile(
        groups[[as.character(k)]], name, method, k)
    }
  }
}
profiles <- bind_rows(profiles)
cat("\n=== K-MEANS k=3: CUSTOMER PROFILES ===\n")
print(profiles %>% filter(Method == "K-Means", k == 3) %>%
        select(Features, Segment, Customers, CustomerSharePct,
               NetRevenueSharePct, FutureHighValuePct, all_of(ext_vars)) %>%
        mutate(across(where(is.numeric), ~round(.x, 1))), n = Inf, width = Inf)

# Same customers, different feature sets: compare partitions with ARI.
agreement <- expand_grid(Method = c("K-Means", "Ward"), k = c(2, 3)) %>%
  mutate(ARI = map2_dbl(Method, k, function(method, k) {
    a <- if (method == "K-Means") rfm_results$kmeans else rfm_results$ward
    b <- if (method == "K-Means") ext_results$kmeans else ext_results$ward
    adjusted_rand(a[[as.character(k)]], b[[as.character(k)]])
  }))
cat("\n=== RFM VS ERFM: ADJUSTED RAND INDEX ===\n")
print(agreement)

rfm_k2 <- spend_labels(rfm_results$kmeans[["2"]])
ext_k2 <- spend_labels(ext_results$kmeans[["2"]])
cat("\n=== K-MEANS k=2: CUSTOMER MOVEMENTS ===\n")
print(table(RFM = rfm_k2, ERFM = ext_k2))
change_profiles <- customers %>%
  mutate(Change = paste(rfm_k2, "to", ext_k2), HighValue = high_value) %>%
  group_by(Change) %>%
  summarise(Customers = n(), FutureHighValuePct = 100 * mean(HighValue),
            across(all_of(ext_vars), median), .groups = "drop")
cat("\n=== WHO MOVES BETWEEN RFM AND ERFM (medians) ===\n")
print(change_profiles %>% mutate(across(where(is.numeric), ~round(.x, 1))),
      width = Inf)

# 8. EXTERNAL VALIDATION WITH THE FUTURE HIGH-VALUE LABEL ---------
# Label = top 20% future net revenue (threshold from training customers,
# shared with the prediction models). Clusters never saw it.
# BCubed precision/recall as in the lecture; ARI vs the label; and
# SegmentAUC: each TEST customer is scored by the high-value rate of their
# segment among TRAINING customers, then ROC-AUC is computed on the test
# set (directly comparable with the prediction models' test AUC).
bcubed <- function(labels, clusters) {
  tab <- table(clusters, labels)
  n <- sum(tab)
  c(Precision = sum(tab^2 / rowSums(tab)) / n,
    Recall = sum(sweep(tab^2, 2, colSums(tab), "/")) / n)
}
auc <- function(score, label) {
  r <- rank(score)
  n1 <- sum(label == 1)
  n0 <- sum(label == 0)
  (sum(r[label == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}
external <- expand_grid(Features = c("Traditional RFM", "Extended RFM"),
                        Method = c("K-Means", "Ward"), k = c(2, 3)) %>%
  pmap_dfr(function(Features, Method, k) {
    fit <- if (Features == "Traditional RFM") rfm_results else ext_results
    groups <- (if (Method == "K-Means") fit$kmeans else fit$ward)[[as.character(k)]]
    b <- bcubed(high_value, groups)
    train_rate <- tapply(high_value[!is_test], groups[!is_test], mean)
    tibble(Features, Method, k,
           BCubedPrecision = b[["Precision"]], BCubedRecall = b[["Recall"]],
           BCubedF1 = 2 * b[["Precision"]] * b[["Recall"]] /
             (b[["Precision"]] + b[["Recall"]]),
           ARI_vs_label = adjusted_rand(groups, high_value),
           SegmentTestAUC = auc(train_rate[as.character(groups[is_test])],
                                high_value[is_test]))
  })
cat("\n=== EXTERNAL VALIDATION: SEGMENTS VS FUTURE HIGH-VALUE ===\n")
print(external %>% mutate(across(where(is.numeric), ~round(.x, 3))), n = Inf)

# 9. FIGURES: QUALITY, STABILITY, PROFILES AND PCA ---------------
theme_set(theme_minimal(base_size = 12))
save_plot <- function(p, filename, w = 8, h = 5) {
  ggsave(file.path(fig_dir, filename), p, width = w, height = h,
         dpi = 300, bg = "white")
}

p <- ggplot(metrics, aes(k, Silhouette, color = Method,
                         linetype = Features,
                         group = interaction(Method, Features))) +
  geom_line() + geom_point() +
  scale_x_continuous(breaks = k_values) +
  labs(title = "Cluster separation (silhouette)", x = "Number of clusters (k)",
       y = "Mean silhouette")
save_plot(p, "clustering_silhouette.png")

p <- ggplot(stability_summary, aes(k, MeanARI, color = Method,
                                  linetype = Features,
                                  group = interaction(Method, Features))) +
  geom_line() + geom_point() +
  scale_x_continuous(breaks = k_values) +
  labs(title = "Stability under 80% customer subsampling",
       x = "Number of clusters (k)", y = "Mean ARI")
save_plot(p, "clustering_stability.png")

# Customer share next to revenue share: a segment holding more revenue
# may simply contain more customers.
p <- profiles %>% filter(k == 3) %>%
  pivot_longer(c(CustomerSharePct, NetRevenueSharePct),
               names_to = "Measure", values_to = "Pct") %>%
  mutate(Measure = recode(Measure, CustomerSharePct = "Customers",
                          NetRevenueSharePct = "Historical net revenue"),
         Segment = factor(Segment, c("Low spend", "Medium spend", "High spend"))) %>%
  ggplot(aes(Segment, Pct, fill = Measure)) +
  geom_col(position = "dodge") + facet_grid(Features ~ Method) +
  scale_fill_manual(values = c(Customers = "#a9c8ef",
                               "Historical net revenue" = "#2a78d6")) +
  labs(title = "Customer share vs revenue share by segment (k=3)",
       x = NULL, y = "Share (%)", fill = NULL) +
  theme(axis.text.x = element_text(angle = 20, hjust = 1),
        legend.position = "bottom")
save_plot(p, "clustering_net_revenue_shares.png", w = 10, h = 6)

# Future high-value rate per segment (external validation).
p <- profiles %>% filter(k == 3) %>%
  mutate(Segment = factor(Segment, c("Low spend", "Medium spend", "High spend"))) %>%
  ggplot(aes(Segment, FutureHighValuePct, fill = Features)) +
  geom_col(position = "dodge") +
  geom_hline(yintercept = 100 * mean(high_value), linetype = "dashed",
             color = "grey40") +
  facet_wrap(~Method) +
  scale_fill_manual(values = c("Traditional RFM" = "#a9c8ef",
                               "Extended RFM" = "#d95f02")) +
  labs(title = "Share of customers who became high-value (Sep-Dec 2011), k=3",
       subtitle = "Dashed line: overall share of high-value customers",
       x = NULL, y = "Future high-value customers (%)", fill = NULL) +
  theme(legend.position = "bottom")
save_plot(p, "clustering_future_high_value.png", w = 9, h = 5)

# PCA is ONLY a 2D view of existing clusters (not a new fit).
plot_pca <- function(x, groups, title, filename) {
  pc <- prcomp(x, center = FALSE, scale. = FALSE)
  variance <- 100 * pc$sdev^2 / sum(pc$sdev^2)
  view <- tibble(PC1 = pc$x[, 1], PC2 = pc$x[, 2],
                 Segment = spend_labels(groups))
  p <- ggplot(view, aes(PC1, PC2, color = Segment)) +
    geom_point(alpha = 0.35, size = 0.8) +
    labs(title = title,
         subtitle = paste0("PC1 + PC2: ", round(sum(variance[1:2]), 1),
                           "% of feature variance"),
         x = paste0("PC1 (", round(variance[1], 1), "%)"),
         y = paste0("PC2 (", round(variance[2], 1), "%)"))
  save_plot(p, filename)
}
for (k in c(2, 3)) {
  plot_pca(rfm_data, rfm_results$kmeans[[as.character(k)]],
           paste("RFM K-Means, k =", k), paste0("rfm_kmeans_k", k, "_pca.png"))
  plot_pca(ext_data, ext_results$kmeans[[as.character(k)]],
           paste("ERFM K-Means, k =", k), paste0("erfm_kmeans_k", k, "_pca.png"))
}
plot_pca(rfm_data, rfm_results$ward[["3"]],
         "RFM Ward, k = 3", "rfm_ward_k3_pca.png")
plot_pca(ext_data, ext_results$ward[["3"]],
         "ERFM Ward, k = 3", "erfm_ward_k3_pca.png")

# Median standardized features make the segments easier to interpret.
# Recency is in days since the last order: a HIGH value means LESS recent.
plot_heatmap <- function(x, groups, title, filename) {
  medians <- as_tibble(x) %>%
    mutate(Segment = spend_labels(groups)) %>%
    group_by(Segment) %>%
    summarise(across(everything(), median), .groups = "drop") %>%
    pivot_longer(-Segment, names_to = "Feature", values_to = "MedianZ") %>%
    mutate(Feature = recode(Feature, Recency = "Recency\n(days since last order)"))
  p <- ggplot(medians, aes(Feature, Segment, fill = MedianZ)) +
    geom_tile(color = "white") +
    geom_text(aes(label = round(MedianZ, 1)), size = 3) +
    scale_fill_gradient2(low = "#2a78d6", mid = "white", high = "#d95f02") +
    labs(title = title, x = NULL, y = NULL,
         fill = "Median scaled\nvalue") +
    theme(axis.text.x = element_text(angle = 25, hjust = 1))
  save_plot(p, filename, w = 9, h = 4.5)
}
plot_heatmap(rfm_data, rfm_results$kmeans[["3"]],
             "RFM K-Means segment profiles (k=3)",
             "rfm_kmeans_k3_profile_heatmap.png")
plot_heatmap(ext_data, ext_results$kmeans[["3"]],
             "ERFM K-Means segment profiles (k=3)",
             "erfm_kmeans_k3_profile_heatmap.png")

# 10. ELBOW AND GAP STATISTIC (AS IN THE CLUSTERING LAB) ----------
# k=2 or k=3 may be preferable for interpretability even if the
# gap statistic suggests more groups. B=50 follows the lab example.
# The gap calculation can take a while: set RUN_GAP <- FALSE to skip.
RUN_GAP <- TRUE
for (name in c("RFM", "ERFM")) {
  x <- if (name == "RFM") rfm_data else ext_data
  elbow <- map_dfr(1:8, function(k) {
    set.seed(500 + k)
    fit <- kmeans(x, centers = k, nstart = 20,
                  iter.max = 200, algorithm = "Lloyd")
    tibble(k = k, WSS = fit$tot.withinss)
  })
  p <- ggplot(elbow, aes(k, WSS)) + geom_line() + geom_point() +
    scale_x_continuous(breaks = 1:8) +
    labs(title = paste(name, "- elbow method"), x = "k", y = "Within-cluster SS")
  save_plot(p, paste0(tolower(name), "_elbow.png"))

  if (RUN_GAP) {
    set.seed(2026)
    gap <- clusGap(x, FUNcluster = function(z, k) {
      kmeans(z, centers = k, nstart = 20,
             iter.max = 200, algorithm = "Lloyd")
    }, K.max = 8, B = 50)
    gap_table <- tibble(k = 1:8, Gap = gap$Tab[, "gap"],
                        SE = gap$Tab[, "SE.sim"])
    recommended <- maxSE(gap_table$Gap, gap_table$SE, method = "firstSEmax")
    cat(name, "gap statistic suggests k =", recommended, "(B = 50)\n")
    p <- ggplot(gap_table, aes(k, Gap)) +
      geom_errorbar(aes(ymin = Gap - SE, ymax = Gap + SE), width = 0.15) +
      geom_line() + geom_point() +
      scale_x_continuous(breaks = 1:8) +
      labs(title = paste(name, "- gap statistic"), x = "k", y = "Gap +/- 1 SE")
    save_plot(p, paste0(tolower(name), "_gap.png"))
  }
}

# 11. SAVE TABLES AND CUSTOMER SEGMENTS ---------------------------
write_csv(feature_summary, file.path(output_dir, "feature_summary.csv"))
write_csv(as.data.frame(correlations) %>% rownames_to_column("Feature"),
          file.path(output_dir, "spearman_correlations.csv"))
write_csv(hopkins, file.path(output_dir, "hopkins.csv"))
write_csv(metrics, file.path(output_dir, "clustering_quality.csv"))
write_csv(stability_raw, file.path(output_dir, "clustering_stability_repetitions.csv"))
write_csv(stability_summary, file.path(output_dir, "clustering_stability_summary.csv"))
write_csv(profiles, file.path(output_dir, "clustering_profiles.csv"))
write_csv(agreement, file.path(output_dir, "rfm_erfm_agreement.csv"))
write_csv(change_profiles, file.path(output_dir, "rfm_erfm_changes.csv"))
write_csv(external, file.path(output_dir, "external_validation.csv"))
# Shared split + label, so GAM/XGBoost can use exactly the same customers.
write_csv(split, file.path(output_dir, "customer_split.csv"))

segments <- customers %>%
  mutate(RFM_KMeans_k2 = spend_labels(rfm_results$kmeans[["2"]]),
         ERFM_KMeans_k2 = spend_labels(ext_results$kmeans[["2"]]),
         RFM_KMeans_k3 = spend_labels(rfm_results$kmeans[["3"]]),
         ERFM_KMeans_k3 = spend_labels(ext_results$kmeans[["3"]]),
         RFM_Ward_k2 = spend_labels(rfm_results$ward[["2"]]),
         ERFM_Ward_k2 = spend_labels(ext_results$ward[["2"]]),
         RFM_Ward_k3 = spend_labels(rfm_results$ward[["3"]]),
         ERFM_Ward_k3 = spend_labels(ext_results$ward[["3"]]))
write_csv(segments, file.path(output_dir, "customer_segments.csv"))

cat("\nCLUSTERING COMPLETE!\n",
    "Tables:", output_dir, "\nFigures:", fig_dir, "\n")
# IMPORTANT: clustering uses historical features ONLY. The future
# high-value label is used only for evaluation (section 8).