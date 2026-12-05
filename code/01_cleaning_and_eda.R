# ONLINE RETAIL — GENERAL EDA + SHARED CLEANING
# Run FIRST. This script saves cleaned data for 02_rfm_preparation.R.
# General EDA uses the full available dataset; prediction uses fixed dates later.

library(tidyverse)
library(lubridate)
library(scales)
library(cowplot)

# 1. Paths: work from project root or code/, via source() or Rscript.
root <- if (file.exists("data/raw/Online Retail.csv")) "." else ".."
raw_file <- file.path(root, "data/raw/Online Retail.csv")
shared_dir <- file.path(root, "data/intermediate")
fig_dir <- file.path(root, "figures")
dir.create(shared_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)
if (!file.exists(raw_file)) stop("Missing data/raw/Online Retail.csv in project folder.")

# 2. Read the CSV. It uses semicolons and decimal commas.
# Keep IDs as text; an invoice number is an identifier, not a quantity.
retail <- read_delim(raw_file, delim = ";", show_col_types = FALSE,
                     locale = locale(decimal_mark = ","),
                     col_types = cols(.default = col_character(),
                                      Quantity = col_integer(), UnitPrice = col_double())) %>%
  mutate(across(c(InvoiceNo, StockCode, Description, CustomerID, Country), str_trim),
         InvoiceDate = dmy_hm(InvoiceDate, tz = "UTC"),
         Revenue = Quantity * UnitPrice,
         Cancelled = str_starts(InvoiceNo, "C"))
if (anyNA(retail$InvoiceDate)) stop("Some invoice dates could not be read.")

# 3. Explore raw data quality BEFORE filtering.
# Save a plain CSV summary (no gt package or xfun dependency).
summary_df <- tibble(Variable = names(retail),
                     Type = map_chr(retail, ~class(.x)[1]),
                     Missing = map_int(retail, ~sum(is.na(.x))),
                     Unique = map_int(retail, ~n_distinct(.x, na.rm = TRUE)))
print(summary_df)
cat("\nRaw rows:", nrow(retail),
    "\nMissing CustomerID:", sum(is.na(retail$CustomerID)),
    "\nExact duplicates:", sum(duplicated(retail)),
    "\nCancellation lines:", sum(retail$Cancelled, na.rm = TRUE), "\n")

# 4. ONE cleaning rule, shared with RFM and prediction.
# Keep known customers, valid merchandise codes and positive prices.
# Keep ordinary purchases AND negative cancellation lines.
# Remove service/adjustment codes, zero quantities and exact duplicates.
service_codes <- c("POST", "DOT", "M", "m", "C2", "D", "S", "B",
                   "BANK CHARGES", "AMAZONFEE", "CRUK", "PADS")
# Three extreme orders immediately cancelled by separate C invoices
# (including 556444, whose cancellation C556445 used StockCode "M").
cancelled_anomaly_invoices <- c("541431", "C541433",
                                "581483", "C581484",
                                "556444", "C556445")
transactions <- retail %>%
  filter(!is.na(CustomerID), CustomerID != "",
         !is.na(InvoiceNo), InvoiceNo != "",
         !is.na(StockCode), StockCode != "",
         !is.na(InvoiceDate), !is.na(Quantity), !is.na(UnitPrice),
         UnitPrice > 0, !StockCode %in% service_codes,
         !InvoiceNo %in% cancelled_anomaly_invoices,
         (!Cancelled & Quantity > 0) | (Cancelled & Quantity < 0)) %>%
  distinct()

# Purchases: needed for Recency, Frequency and purchase-based EDA.
# Transactions: includes negative returns for NET monetary values.
purchases <- transactions %>% filter(!Cancelled)
saveRDS(purchases, file.path(shared_dir, "all_purchases.rds"))
saveRDS(transactions, file.path(shared_dir, "valid_transactions.rds"))
cat("Cleaned purchases:", nrow(purchases),
    "| Signed transaction lines:", nrow(transactions),
    "| Purchase customers:", n_distinct(purchases$CustomerID), "\n")

# Explore cleaned data summary AFTER filtering.
summary_cleaned_df <- tibble(Variable = names(transactions),
                             Type = map_chr(transactions, ~class(.x)[1]),
                             Missing = map_int(transactions, ~sum(is.na(.x))),
                             Unique = map_int(transactions, ~n_distinct(.x, na.rm = TRUE)))
print(summary_cleaned_df)

# 5. Plot helpers. Every plot is saved explicitly, not via last_plot().
blue <- "#2a78d6"
theme_set(theme_minimal(base_size = 12))
save_plot <- function(p, name, w = 8, h = 4.5) {
  ggsave(file.path(fig_dir, name), plot = p, width = w, height = h,
         dpi = 300, bg = "white")
}

# 6. Purchase unit price distribution (log scale).
p <- ggplot(purchases, aes(UnitPrice)) +
  geom_histogram(bins = 50, fill = blue) +
  scale_x_log10(labels = label_number(prefix = "£")) +
  labs(title = "Unit price", x = "Price (log scale)", y = "Lines")
save_plot(p, "eda_unit_price.png")

# 7. Monthly NET merchandise revenue = sales minus cancellations.
# Count active customers from purchases (a return is not a new purchase).
monthly_revenue <- transactions %>%
  mutate(Month = floor_date(InvoiceDate, "month")) %>%
  group_by(Month) %>% summarise(NetRevenue = sum(Revenue), .groups = "drop")
monthly_customers <- purchases %>%
  mutate(Month = floor_date(InvoiceDate, "month")) %>%
  group_by(Month) %>% summarise(Customers = n_distinct(CustomerID), .groups = "drop")
monthly <- left_join(monthly_revenue, monthly_customers, by = "Month")
print(monthly)

# 8. Top countries by net merchandise revenue.
countries <- transactions %>% group_by(Country) %>%
  summarise(NetRevenue = sum(Revenue), .groups = "drop") %>%
  arrange(desc(NetRevenue))
p <- countries %>% slice_head(n = 10) %>%
  ggplot(aes(NetRevenue, fct_reorder(Country, NetRevenue))) +
  geom_col(fill = blue) +
  scale_x_continuous(labels = label_number(prefix = "£", scale = 1e-3, suffix = "k")) +
  labs(title = "Top 10 countries by net merchandise revenue", x = "Net revenue", y = NULL)
save_plot(p, "eda_countries.png")

p <- countries %>% filter(Country != "United Kingdom") %>% slice_head(n = 10) %>%
  ggplot(aes(NetRevenue, fct_reorder(Country, NetRevenue))) +
  geom_col(fill = blue) +
  labs(title = "Top countries excluding the UK", x = "Net revenue (£)", y = NULL)
save_plot(p, "eda_countries_no_uk.png")

products <- transactions %>% group_by(StockCode, Description) %>%
  summarise(NetRevenue = sum(Revenue), .groups = "drop")
p <- products %>% slice_max(NetRevenue, n = 10, with_ties = FALSE) %>%
  ggplot(aes(NetRevenue, fct_reorder(Description, NetRevenue))) +
  geom_col(fill = blue) +
  labs(title = "Top 10 products by net merchandise revenue", x = "Net revenue (£)", y = NULL)
save_plot(p, "eda_products.png", w = 9)

# 10. Paper figure: cleaned dataset overview (quantity brackets + monthly net revenue).
p_qty_clean <- purchases %>%
  mutate(QtyGroup = cut(Quantity, breaks = c(0, 1, 5, 11, 23, 99, Inf),
                        labels = c("1", "2-5", "6-11", "12-23", "24-99", "100+"))) %>%
  count(QtyGroup) %>%
  mutate(Share = n / sum(n)) %>%
  ggplot(aes(QtyGroup, n)) +
  geom_col(fill = blue, width = 0.7) +
  geom_text(aes(label = percent(Share, accuracy = 0.1)),
            vjust = -0.4, size = 3, color = "#52514e") +
  scale_y_continuous(labels = label_number(scale = 1e-3, suffix = "k"),
                     expand = expansion(mult = c(0, 0.12))) +
  labs(title = "A. Quantity per purchase line",
       x = "Units per line", y = "Purchase lines") +
  theme(panel.grid.major.x = element_blank(),
        plot.title = element_text(face = "bold", size = 11))

monthly_plot <- monthly %>%
  mutate(MonthDate = as.Date(Month),
         FullMonth = MonthDate < max(MonthDate))

p_rev_clean <- ggplot(monthly_plot, aes(MonthDate, NetRevenue, fill = FullMonth)) +
  geom_col(width = 23) +
  geom_vline(xintercept = as.Date("2011-08-17"), linetype = "dashed", color = "#52514e") +
  annotate("text", x = as.Date("2011-04-01"), y = 1.22e6,
           label = "Observation (Dec–Aug)", size = 3.1, color = "#52514e") +
  annotate("text", x = as.Date("2011-10-20"), y = 1.22e6,
           label = "Outcome (Sep–Dec)", size = 3.1, color = "#52514e") +
  scale_fill_manual(values = c(`TRUE` = blue, `FALSE` = "#a9c8ef"), guide = "none") +
  scale_x_date(date_breaks = "2 months",
               labels = function(x) paste(month.abb[month(x)], year(x), sep = "\n")) +
  scale_y_continuous(labels = label_number(prefix = "£", scale = 1e-3, suffix = "k"),
                     expand = expansion(mult = c(0, 0.18))) +
  labs(title = "B. Monthly net merchandise revenue",
       caption = "Light bar: partial Dec 2011 (1–9 Dec).",
       x = NULL, y = "Net revenue") +
  theme(panel.grid.major.x = element_blank(),
        plot.title = element_text(face = "bold", size = 11),
        plot.caption = element_text(size = 8.5, color = "#52514e"))

p_overview <- plot_grid(p_qty_clean, p_rev_clean, ncol = 2, align = "h", rel_widths = c(1, 1.15))
save_plot(p_overview, "eda_cleaned_overview.png", w = 10, h = 4.2)

cat("\nEDA finished. Cleaned .rds files saved to:", shared_dir,
    "\nFigures saved to:", fig_dir, "\n")
