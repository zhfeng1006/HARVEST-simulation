#!/usr/bin/env Rscript
# Native randomForest candidate library. No package other than randomForest is used.
# Rscript --vanilla r_forest_library.R exchange_dir seed J ntree nodesize 1,2,3
# Predictions are laid out candidate-major, class-minor: m0_c0,...,m0_c(J-1),...

options(stringsAsFactors = FALSE, digits = 17, warn = 1)

main <- function() {
  args <- commandArgs(trailingOnly = TRUE)
  if (length(args) != 6L) {
    stop(paste("Usage: Rscript --vanilla r_forest_library.R",
               "exchange_dir library_seed classes ntree nodesize candidate_dims_csv"))
  }
  exchange_dir <- normalizePath(args[[1L]], mustWork = TRUE)
  parse_integer <- function(text, name, lower = 1L) {
    number <- suppressWarnings(as.numeric(text))
    if (length(number) != 1L || !is.finite(number) || number != floor(number) ||
        number < lower || number > .Machine$integer.max) {
      stop(sprintf("%s must be an integer in [%s, %s].", name, lower,
                   .Machine$integer.max))
    }
    as.integer(number)
  }
  library_seed <- parse_integer(args[[2L]], "library_seed", 0L)
  classes <- parse_integer(args[[3L]], "classes", 2L)
  ntree <- parse_integer(args[[4L]], "ntree")
  nodesize <- parse_integer(args[[5L]], "nodesize")
  dimensions_text <- strsplit(args[[6L]], ",", fixed = TRUE)[[1L]]
  candidate_dims <- vapply(dimensions_text, parse_integer, integer(1L),
                           name = "candidate dimension")
  if (!length(candidate_dims) || anyDuplicated(candidate_dims)) {
    stop("Candidate dimensions must be a nonempty list of unique integers.")
  }
  if (!requireNamespace("randomForest", quietly = TRUE)) {
    stop("The randomForest R package must be installed before this script runs.")
  }
  output <- function(name) file.path(exchange_dir, name)
  writeLines(capture.output(sessionInfo()), output("sessionInfo.txt"))

  read_features <- function(path, expected_names = NULL, expected_n = NULL) {
    data <- read.csv(path, check.names = FALSE, stringsAsFactors = FALSE)
    if (!nrow(data) || !ncol(data) || anyDuplicated(names(data)) ||
        !all(vapply(data, is.numeric, logical(1L))) ||
        !all(is.finite(as.matrix(data)))) {
      stop(sprintf("Feature file must contain a finite nonempty numeric matrix: %s", path))
    }
    if (!is.null(expected_names) && !identical(names(data), expected_names)) {
      stop(sprintf("Feature headers/order differ from training data: %s", path))
    }
    if (!is.null(expected_n) && nrow(data) != expected_n) {
      stop(sprintf("Prediction row count does not match the manifest: %s", path))
    }
    data
  }
  train_x <- read_features(output("train_x.csv"))
  p <- ncol(train_x)
  feature_names <- paste0("x", seq_len(p) - 1L)
  if (!identical(names(train_x), feature_names)) {
    stop("Training headers must be x0,x1,... in zero-based feature order.")
  }
  if (any(candidate_dims > p)) stop("A candidate dimension exceeds the input dimension.")
  outcome <- read.csv(output("train_y.csv"), check.names = FALSE)
  if (!identical(names(outcome), "y") || nrow(outcome) != nrow(train_x)) {
    stop("train_y.csv must have one y column and the same row count as train_x.csv.")
  }
  y_numeric <- suppressWarnings(as.numeric(outcome$y))
  if (anyNA(y_numeric) || any(!is.finite(y_numeric)) ||
      any(y_numeric != floor(y_numeric)) || any(y_numeric < 0L | y_numeric >= classes)) {
    stop("Training labels must be integers from 0 through classes-1.")
  }
  class_names <- as.character(seq_len(classes) - 1L)
  train_y <- factor(y_numeric, levels = seq_len(classes) - 1L, labels = class_names)
  class_counts <- table(train_y)
  if (any(class_counts == 0L)) {
    stop("Every class must occur in training data; native randomForest rejects empty classes.")
  }

  manifest <- read.csv(output("prediction_manifest.csv"), check.names = FALSE)
  if (!("nrow" %in% names(manifest)) && "expected_nrow" %in% names(manifest)) {
    names(manifest)[names(manifest) == "expected_nrow"] <- "nrow"
  }
  if (!("p" %in% names(manifest)) && "expected_p" %in% names(manifest)) {
    names(manifest)[names(manifest) == "expected_p"] <- "p"
  }
  if (!all(c("set_id", "file", "nrow", "p") %in% names(manifest)) || !nrow(manifest)) {
    stop("Prediction manifest needs nonempty set_id,file,nrow,p columns.")
  }
  manifest$set_id <- as.character(manifest$set_id)
  manifest$file <- as.character(manifest$file)
  if (anyNA(manifest$set_id) || anyDuplicated(manifest$set_id) ||
      any(!grepl("^[A-Za-z0-9_-]+$", manifest$set_id))) {
    stop("Prediction set IDs must be unique nonempty letters, digits, underscores or hyphens.")
  }
  if (anyNA(manifest$file) || any(!nzchar(manifest$file))) {
    stop("Every manifest row needs a file path.")
  }
  manifest$nrow <- vapply(as.character(manifest$nrow), parse_integer, integer(1L),
                          name = "manifest nrow")
  manifest$p <- vapply(as.character(manifest$p), parse_integer, integer(1L),
                       name = "manifest p")
  if (any(manifest$p != p)) stop("Manifest p must match the full training input dimension.")
  prediction_data <- lapply(seq_len(nrow(manifest)), function(i) {
    file <- manifest$file[[i]]
    absolute <- grepl("^([A-Za-z]:[/\\\\]|/|\\\\\\\\)", file)
    path <- if (absolute) file else file.path(exchange_dir, file)
    read_features(path, feature_names, manifest$nrow[[i]])
  })
  m <- length(candidate_dims)
  probabilities <- lapply(seq_len(nrow(manifest)), function(i) {
    matrix(NA_real_, nrow = manifest$nrow[[i]], ncol = m * classes)
  })
  prediction_headers <- unlist(lapply(seq_len(m) - 1L, function(index) {
    paste0("m", index, "_c", seq_len(classes) - 1L)
  }), use.names = FALSE)

  rng_records <- list()
  terminal_records <- list()
  record_rng <- function(context) {
    rng_records[[length(rng_records) + 1L]] <<- data.frame(
      context = context,
      state = paste(get(".Random.seed", envir = .GlobalEnv), collapse = " ")
    )
  }
  # This handler also preserves the RNG audit if fitting/prediction raises an error.
  on.exit({
    if (length(rng_records)) {
      write.csv(do.call(rbind, rng_records), output("rng_states.csv"), row.names = FALSE)
    }
    if (length(terminal_records)) {
      write.csv(do.call(rbind, terminal_records), output("tree_terminal_counts.csv"),
                row.names = FALSE)
    }
  }, add = TRUE)
  # Exactly one set.seed call per complete library, preserving native sequential RNG use.
  set.seed(library_seed)
  record_rng("library_set_seed_once")
  metadata <- c(
    R_version = R.version.string,
    randomForest_version = as.character(utils::packageVersion("randomForest")),
    library_seed = as.character(library_seed),
    set_seed_calls = "1",
    classes = as.character(classes),
    class_levels = paste(class_names, collapse = ","),
    training_class_counts = paste(as.integer(class_counts), collapse = ","),
    n_train = as.character(nrow(train_x)), p = as.character(p),
    ntree = as.character(ntree), nodesize = as.character(nodesize),
    pilot_nodesize = "5", pilot_mtry = as.character(max(1L, floor(sqrt(p)))),
    candidate_dims = paste(candidate_dims, collapse = ","),
    mtry_rule = "max(1,floor(sqrt(q)))", replace = "TRUE",
    importance_type = "1", importance_scale = "TRUE",
    importance_scale_assumption = "current reconstruction uses package default TRUE; historical setting unverified",
    importance_tie_break = "ascending zero-based feature index",
    prediction_type = "vote", norm_votes = "TRUE",
    prediction_layout = "candidate-major,class-minor,zero-based",
    prediction_set_order = paste(manifest$set_id, collapse = ","),
    RNGkind = paste(RNGkind(), collapse = ";"),
    nodesize_definition = "native randomForest stopping parameter; not sklearn min_samples_leaf"
  )
  write.csv(data.frame(key = names(metadata), value = unname(metadata)),
            output("metadata.csv"), row.names = FALSE)

  record_rng("before_pilot_fit")
  pilot <- randomForest::randomForest(
    x = train_x, y = train_y, ntree = ntree,
    mtry = max(1L, floor(sqrt(p))), nodesize = 5L,
    importance = TRUE, replace = TRUE, keep.forest = TRUE,
    norm.votes = TRUE
  )
  record_rng("after_pilot_fit")
  importance_matrix <- randomForest::importance(pilot, type = 1, scale = TRUE)
  if (is.null(dim(importance_matrix)) || nrow(importance_matrix) != p ||
      ncol(importance_matrix) != 1L ||
      !identical(rownames(importance_matrix), feature_names)) {
    stop("Unexpected native randomForest permutation-importance structure.")
  }
  importance_values <- as.numeric(importance_matrix[, 1L])
  if (any(!is.finite(importance_values))) stop("Pilot importance contains nonfinite values.")
  feature_index0 <- seq_len(p) - 1L
  importance_table <- data.frame(feature_index0 = feature_index0,
                                 feature_name = feature_names,
                                 importance = importance_values)
  feature_order <- order(-importance_values, feature_index0, method = "radix")
  order_table <- importance_table[feature_order, , drop = FALSE]
  order_table <- data.frame(rank = seq_len(p), order_table, row.names = NULL)
  write.csv(importance_table, output("importance.csv"), row.names = FALSE)
  write.csv(order_table, output("order.csv"), row.names = FALSE)
  rm(pilot)

  for (candidate in seq_len(m)) {
    q <- candidate_dims[[candidate]]
    selected <- feature_order[seq_len(q)]
    mtry <- max(1L, floor(sqrt(q)))
    context <- paste0("candidate_", candidate - 1L, "_q", q)
    record_rng(paste0("before_", context, "_fit"))
    model <- randomForest::randomForest(
      x = train_x[, selected, drop = FALSE], y = train_y,
      ntree = ntree, mtry = mtry, nodesize = nodesize,
      importance = FALSE, replace = TRUE, keep.forest = TRUE,
      norm.votes = TRUE
    )
    record_rng(paste0("after_", context, "_fit"))
    total_nodes <- as.integer(model$forest$ndbigtree)
    terminal_records[[candidate]] <- data.frame(
      candidate_index0 = candidate - 1L, candidate_dim = q,
      tree_index1 = seq_len(ntree), total_nodes = total_nodes,
      terminal_nodes = (total_nodes + 1L) %/% 2L,
      mtry = mtry, nodesize = nodesize
    )
    for (set_index in seq_len(nrow(manifest))) {
      set_context <- paste0(context, "_predict_", manifest$set_id[[set_index]])
      record_rng(paste0("before_", set_context))
      votes <- stats::predict(
        model, newdata = prediction_data[[set_index]][, selected, drop = FALSE],
        type = "vote", norm.votes = TRUE
      )
      record_rng(paste0("after_", set_context))
      if (is.null(dim(votes)) || nrow(votes) != manifest$nrow[[set_index]] ||
          ncol(votes) != classes || !all(class_names %in% colnames(votes))) {
        stop("Unexpected native randomForest prediction dimensions/class labels.")
      }
      votes <- votes[, class_names, drop = FALSE]
      if (any(!is.finite(votes)) || any(votes < 0 | votes > 1) ||
          any(abs(rowSums(votes) - 1) > 1e-10) ||
          any(abs(votes * ntree - round(votes * ntree)) > 1e-7)) {
        stop("Native predictions failed finite probability, sum, or vote-grid validation.")
      }
      columns <- (candidate - 1L) * classes + seq_len(classes)
      probabilities[[set_index]][, columns] <- votes
    }
    rm(model)
  }
  for (set_index in seq_len(nrow(manifest))) {
    result <- probabilities[[set_index]]
    if (any(!is.finite(result))) stop("An incomplete prediction block remains.")
    colnames(result) <- prediction_headers
    write.csv(result, output(paste0("prediction_", manifest$set_id[[set_index]], ".csv")),
              row.names = FALSE)
  }
  record_rng("library_complete")
  message(sprintf("Native R library completed: %s candidates, %s prediction sets, J=%s.",
                  m, nrow(manifest), classes))
}

tryCatch(main(), error = function(error) {
  message("Native R library failed: ", conditionMessage(error))
  quit(save = "no", status = 1L)
})
