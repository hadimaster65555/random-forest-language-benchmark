#!/usr/bin/env Rscript
# Run one ranger random forest fit and write predictions + timings as JSON.
# Usage: Rscript run_ranger.R TASK TRAIN_TSV TEST_TSV CONFIG_JSON OUTPUT_JSON

suppressPackageStartupMessages({
  library(ranger)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 5) {
  stop("expected TASK TRAIN_TSV TEST_TSV CONFIG_JSON OUTPUT_JSON")
}
task <- args[[1]]
train_path <- args[[2]]
test_path <- args[[3]]
config_path <- args[[4]]
output_path <- args[[5]]

config <- fromJSON(config_path, simplifyVector = TRUE)
threads <- if (is.null(config$threads)) 1L else as.integer(config$threads)

read_numeric_table <- function(path) {
  df <- read.table(
    path,
    header = FALSE,
    sep = "\t",
    quote = "",
    comment.char = "",
    colClasses = "numeric",
    check.names = FALSE
  )
  as.matrix(df)
}

fmt <- function(...) sprintf(...)

train <- read_numeric_table(train_path)
test <- read_numeric_table(test_path)
p <- ncol(train) - 1L
x_train <- train[, 1:p, drop = FALSE]
y_train <- train[, p + 1L]
x_test <- test
colnames(x_train) <- paste0("V", seq_len(p))
colnames(x_test) <- paste0("V", seq_len(p))
train_df <- as.data.frame(x_train)

forest_args <- list(
  num.trees = as.integer(config$trees),
  mtry = as.integer(config$max_features_resolved),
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

result <- list(
  engine = "ranger",
  version = as.character(packageVersion("ranger")),
  r_version = R.version.string,
  task = task,
  train_rows = nrow(x_train),
  test_rows = nrow(x_test),
  features = p
)

if (task == "classification") {
  k <- as.integer(config$classes)
  labels <- factor(as.integer(y_train), levels = 0:(k - 1L))
  train_df$y <- labels

  fit_args <- c(
    list(formula = y ~ ., data = train_df, probability = TRUE, splitrule = "gini"),
    forest_args
  )
  started <- proc.time()[["elapsed"]]
  fit <- do.call(ranger, fit_args)
  train_ns <- round((proc.time()[["elapsed"]] - started) * 1e9)

  test_df <- as.data.frame(x_test)
  started <- proc.time()[["elapsed"]]
  prediction <- predict(fit, data = test_df, num.threads = threads)
  predict_ns <- round((proc.time()[["elapsed"]] - started) * 1e9)

  probs <- prediction$predictions
  if (!is.matrix(probs)) {
    stop("ranger probability prediction was not a matrix")
  }
  expected <- as.character(0:(k - 1L))
  missing <- setdiff(expected, colnames(probs))
  if (length(missing) > 0L) {
    stop(fmt("ranger probability columns missing: %s", paste(missing, collapse = ",")))
  }
  probs <- probs[, expected, drop = FALSE]
  class_labels <- max.col(probs, ties.method = "first") - 1L

  result$model_config <- modifyList(
    forest_args,
    list(probability = TRUE, splitrule = "gini", classification = "formula factor")
  )
  result$probabilities <- as.numeric(t(probs))
  result$labels <- as.integer(class_labels)
} else if (task == "regression") {
  fit_args <- c(list(formula = y ~ ., data = cbind(train_df, y = y_train)), forest_args)
  started <- proc.time()[["elapsed"]]
  fit <- do.call(ranger, fit_args)
  train_ns <- round((proc.time()[["elapsed"]] - started) * 1e9)

  test_df <- as.data.frame(x_test)
  started <- proc.time()[["elapsed"]]
  prediction <- predict(fit, data = test_df, num.threads = threads)
  predict_ns <- round((proc.time()[["elapsed"]] - started) * 1e9)

  result$model_config <- modifyList(
    forest_args,
    list(probability = FALSE, splitrule = "variance")
  )
  result$predictions <- as.numeric(prediction$predictions)
} else {
  stop(fmt("unknown task: %s", task))
}

result$train_ns <- train_ns
result$predict_ns <- predict_ns
write_json(result, output_path, auto_unbox = TRUE, digits = NA, pretty = TRUE)
