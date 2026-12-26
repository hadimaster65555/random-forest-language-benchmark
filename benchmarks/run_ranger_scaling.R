#!/usr/bin/env Rscript
# Run ranger on binary float64 scaling matrices.
# Usage: Rscript run_ranger_scaling.R train_x.f64 train_y.f64 test_x.f64 config.json output.json

suppressPackageStartupMessages({
  library(ranger)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 5) {
  stop("expected train_x.f64 train_y.f64 test_x.f64 config.json output.json")
}
train_x_path <- args[[1]]
train_y_path <- args[[2]]
test_x_path <- args[[3]]
config_path <- args[[4]]
output_path <- args[[5]]

config <- fromJSON(config_path, simplifyVector = TRUE)
rows <- as.integer(config$train_rows)
columns <- as.integer(config$features)
test_rows <- as.integer(config$test_rows)
classes <- as.integer(config$classes)
threads <- if (is.null(config$threads)) 1L else as.integer(config$threads)

read_f64_vector <- function(path, expected) {
  con <- file(path, "rb")
  on.exit(close(con))
  values <- readBin(con, what = "double", n = expected, size = 8, endian = "little")
  if (length(values) != expected) {
    stop(sprintf("%s: expected %d float64 values, got %d", path, expected, length(values)))
  }
  values
}

read_f64_matrix <- function(path, nrow, ncol) {
  values <- read_f64_vector(path, nrow * ncol)
  # readBin gives row-major values; assigning dims column-major then transposing
  # yields the intended row-major nrow x ncol matrix.
  dim(values) <- c(ncol, nrow)
  result <- t(values)
  rm(values)
  result
}

x_train <- read_f64_matrix(train_x_path, rows, columns)
y_raw <- read_f64_vector(train_y_path, rows)
if (!all(y_raw == floor(y_raw))) {
  stop("classification targets must be integer-coded")
}
y_train <- factor(as.integer(y_raw), levels = 0:(classes - 1L))
x_test <- read_f64_matrix(test_x_path, test_rows, columns)

colnames(x_train) <- paste0("V", seq_len(columns))
colnames(x_test) <- paste0("V", seq_len(columns))
train_df <- as.data.frame(x_train)
train_df$y <- y_train

forest_args <- list(
  formula = y ~ .,
  data = train_df,
  probability = TRUE,
  splitrule = "gini",
  num.trees = as.integer(config$trees),
  mtry = as.integer(config$max_features),
  min.node.size = as.integer(config$ranger_min_node_size),
  min.bucket = as.integer(config$min_samples_leaf),
  max.depth = as.integer(config$max_depth),
  replace = isTRUE(config$bootstrap),
  sample.fraction = as.numeric(config$sample_fraction),
  num.threads = threads,
  write.forest = TRUE,
  oob.error = FALSE,
  verbose = FALSE,
  seed = as.integer(config$seed)
)

started <- proc.time()[["elapsed"]]
fit <- do.call(ranger, forest_args)
train_ns <- round((proc.time()[["elapsed"]] - started) * 1e9)

test_df <- as.data.frame(x_test)
started <- proc.time()[["elapsed"]]
prediction <- predict(fit, data = test_df, num.threads = threads)
predict_ns <- round((proc.time()[["elapsed"]] - started) * 1e9)

probs <- prediction$predictions
if (!is.matrix(probs)) {
  stop("ranger probability prediction was not a matrix")
}
expected <- as.character(0:(classes - 1L))
missing <- setdiff(expected, colnames(probs))
if (length(missing) > 0L) {
  stop(sprintf("ranger probability columns missing: %s", paste(missing, collapse = ",")))
}
probs <- probs[, expected, drop = FALSE]
labels <- max.col(probs, ties.method = "first") - 1L

result <- list(
  engine = "ranger",
  version = as.character(packageVersion("ranger")),
  r_version = R.version.string,
  task = "classification",
  model_config = list(
    probability = TRUE,
    splitrule = "gini",
    num.trees = as.integer(config$trees),
    mtry = as.integer(config$max_features),
    min.node.size = as.integer(config$ranger_min_node_size),
    min.bucket = as.integer(config$min_samples_leaf),
    max.depth = as.integer(config$max_depth),
    replace = isTRUE(config$bootstrap),
    sample.fraction = as.numeric(config$sample_fraction),
    num.threads = threads,
    oob.error = FALSE,
    seed = as.integer(config$seed)
  ),
  train_ns = train_ns,
  predict_ns = predict_ns,
  train_rows = rows,
  test_rows = test_rows,
  features = columns,
  probabilities = as.numeric(t(probs)),
  labels = as.integer(labels)
)
write_json(result, output_path, auto_unbox = TRUE, digits = NA, pretty = TRUE)
