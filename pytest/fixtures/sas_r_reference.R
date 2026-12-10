# Regenerate tiny deterministic SAS operator fixtures; never runs sasfclust/CV.
args <- commandArgs(trailingOnly = TRUE)
out <- args[[1]]
dir.create(out, recursive = TRUE, showWarnings = FALSE)
options(digits = 17)
options(error = function() { traceback(15); quit(save = "no", status = 1) })
suppressPackageStartupMessages(library(sasfunclust))
original <- asNamespace("sasfunclust")
save <- function(name, value) {
  # Windows filenames are case insensitive: Gamma and gamma need distinct names.
  name <- gsub("Gamma", "covariance", name, fixed = TRUE)
  name <- gsub("gamma", "effects", name, fixed = TRUE)
  write.table(as.matrix(value), file.path(out, paste0(name, ".csv")),
    sep = ",", row.names = FALSE, col.names = FALSE, quote = FALSE)
}
N <- 3; q <- 5; nt <- 6; grid <- seq(0, 1, length.out = nt)
X <- cbind(sin(grid) + 0.1, cos(grid) + 0.2, grid^2 - 0.1)
data <- list(x = matrix(as.vector(X), ncol = 1), timeindex = rep(seq_len(nt), N), curve = rep(seq_len(N), each = nt))
save("X", X); save("grid", grid)
init_X <- cbind(sin(grid) + 0.1, sin(grid) + 0.11,
  cos(grid) + 0.2, cos(grid) + 0.21, grid^2 - 0.1, grid^2 - 0.09)
init_data <- list(x = matrix(as.vector(init_X), ncol = 1),
  timeindex = rep(seq_len(nt), 6), curve = rep(seq_len(6), each = nt))
save("init_X", init_X)
for (G in c(1, 2, 3)) {
  prefix <- paste0("G", G, "_")
  init <- original$sasfclustinit(init_data, pert = 0.02, grid = grid, q = q, G = G,
    der = 2, gamma_ada = 1, lambda_s_ini = NULL, init = "hierarchical", varcon = "diagonal")
  labels <- apply(init$vars$piigivej, 1, which.max)
  for (key in c("FullS", "W", "AW_vec", "P_tot")) save(paste0(prefix, "init_", key), init[[key]])
  for (key in c("mu", "Gamma", "pi", "sigma")) save(paste0(prefix, "init_", key), init$parameters[[key]])
  save(paste0(prefix, "init_labels"), labels)
  save(paste0(prefix, "init_gamma"), matrix(init$vars$gamma, nrow = 6 * G, ncol = q))
  if (G == 1) next
  FullS <- outer(grid, 0:(q - 1), "^")
  S <- FullS[data$timeindex, ]
  W <- diag(seq(0.1, 0.5, length.out = q))
  mu <- matrix(seq_len(G * q) / 20, nrow = G, byrow = TRUE)
  Gamma <- diag(seq(0.01, 0.05, length.out = q))
  pi <- seq_len(G) / sum(seq_len(G))
  posterior <- matrix(seq_len(N * G), nrow = N, byrow = TRUE)
  posterior <- posterior / rowSums(posterior)
  gamma <- array(seq_len(N * G * q) / 1000, c(N, G, q))
  gcov <- gprod <- matrix(0, q, N * q)
  for (i in seq_len(N)) {
    gi <- matrix(gamma[i, , ], G, q)
    ci <- diag(rep(0.02 + i / 1000, q))
    gcov[, ((i - 1) * q + 1):(i * q)] <- ci
    gprod[, ((i - 1) * q + 1):(i * q)] <- t(gi) %*% diag(posterior[i, ]) %*% gi + ci
  }
  AW <- 1 / abs(init$P %*% mu)
  weights <- rep(seq(0.1, 0.5, length.out = q), each = G * (G - 1) / 2)
  AW_vec <- as.vector(AW) * weights
  par <- list(mu = mu, sigma = 0.4, pi = pi, Gamma = Gamma)
  vars <- list(gamma = gamma, piigivej = posterior, gprod = gprod, gcov = gcov)
  state <- list(FullS = FullS, W = W, P_tot = init$P_tot, AW_vec = AW_vec,
    mu = mu, Gamma = Gamma, pi = pi, sigma = 0.4, posterior = posterior,
    gamma = matrix(gamma, nrow = N * G, ncol = q), gcov = gcov, gprod = gprod)
  for (key in names(state)) save(paste0(prefix, key), state[[key]])
  nd <- original$get_numden(data$x, data$curve, data$timeindex, S, posterior, gcov, rep(nt, N), gamma)
  save(paste0(prefix, "num"), nd[[1]]); save(paste0(prefix, "den"), nd[[2]])
  save(paste0(prefix, "noise"), original$get_sigma(data$x, data$curve, data$timeindex, S, posterior, gcov, rep(nt, N), gamma, mu))
  save(paste0(prefix, "loglik"), original$loglik(par, data = data, vars = vars,
    FullS = FullS, W = W, AW_vec = AW_vec, P_tot = init$P_tot, lambda_s = 0.03, lambda_l = 0.07))
  save(paste0(prefix, "raw_loglik"), original$loglik(par, data = data, vars = vars, FullS = FullS))
  step <- original$sasfclustMstep(par, data, vars, S, 1e-7, FALSE, 0.03, 0.07,
    W, AW_vec, init$P_tot, list(eps_diff = 1e-6, MAX_iter_LQA = 3, eps_LQA = 0),
    0, NULL, varcon = "diagonal")
  for (key in c("mu", "Gamma", "pi", "sigma")) save(paste0(prefix, "mstep_", key), step[[key]])
  estep <- original$sasfclustEstep(par, data, vars, S, FALSE)
  save(paste0(prefix, "estep_gamma"), matrix(estep$gamma, N * G, q))
  for (key in c("piigivej", "gprod", "gcov"))
    save(paste0(prefix, "estep_", if (key == "piigivej") "posterior" else key), estep[[key]])
}
for (scenario in c("regular_gcv", "irregular_gcv")) {
  observations <- init_data
  if (scenario == "irregular_gcv") {
    positions <- list(c(1, 2, 3, 5, 6), c(1, 2, 3, 5, 6),
      c(1, 2, 4, 5, 6), c(1, 2, 4, 5, 6),
      c(1, 3, 4, 5, 6), c(1, 3, 4, 5, 6))
    observations <- list(x = matrix(unlist(lapply(1:6, function(i) init_X[positions[[i]], i])), ncol = 1),
      timeindex = unlist(positions), curve = rep(1:6, each = 5))
  }
  initial <- original$sasfclustinit(observations, pert = NULL, grid = grid,
    q = 5, G = 3, der = 2, gamma_ada = 1, lambda_s_ini = NULL,
    init = "hierarchical", varcon = "diagonal")
  save(paste0(scenario, "_x"), observations$x)
  save(paste0(scenario, "_timeindex"), observations$timeindex)
  save(paste0(scenario, "_curve"), observations$curve)
  labels <- apply(initial$vars$piigivej, 1, which.max)
  stopifnot(all(table(labels) >= 2))
  save(paste0(scenario, "_labels"), labels)
  for (key in c("mu", "Gamma", "pi", "sigma"))
    save(paste0(scenario, "_", key), initial$parameters[[key]])
  save(paste0(scenario, "_AW_vec"), initial$AW_vec)
}
comb <- expand.grid(c(3, 2), c(0.005, 0.001), c(0.1, 0.01))
scores <- c(1, 2, 3, 3, 2, 4, 4, 3); sds <- seq(0.1, 0.8, length.out = 8)
save("msd_combinations", as.matrix(comb)); save("msd_scores", scores); save("msd_sds", sds)
save("msd_result", original$get_msdrule(scores, sds, comb, 1, 0, 1))
permutation <- c(11, 2, 7, 4, 9, 1, 5, 10, 3, 8, 6)
folds <- split(permutation, cut(seq_len(11), breaks = 3, labels = FALSE))
save("fold_groups", do.call(rbind, lapply(seq_along(folds), function(i) cbind(i - 1, folds[[i]] - 1))))
writeLines(c(R.version.string, paste("sasfunclust", packageVersion("sasfunclust")),
  "Only deterministic initialization (hierarchical/G=1) and local operators; no full fit or CV."), file.path(out, "PROVENANCE.txt"))
cat("Tiny SAS references generated; no full fit or CV.\n")
