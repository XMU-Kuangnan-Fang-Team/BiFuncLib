# Generate tiny kernel references from an externally supplied original R tree.
# No full model, CV, permutation search, or timing experiment is run.
# Usage: Rscript --vanilla reference_kernel_fixtures.R <sources-root> <output.json>
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2L)
root <- normalizePath(args[[1]], winslash = "/", mustWork = TRUE)
output <- args[[2]]
paths <- c(
  pf = "FunPF-original/github_code_biclustering/Main_functions.R",
  sparse = "FunSparse-original/SparseFunctClust.R",
  local_fit = "local-original/R/fit_models.R",
  local_prox = "local-original/R/proximal_functions.R"
)
files <- setNames(file.path(root, paths), names(paths))
stopifnot(all(file.exists(files)))
suppressPackageStartupMessages(library(Matrix))

pf <- new.env(parent = .GlobalEnv)
sys.source(files[["pf"]], envir = pf)
n <- q <- 3L
p <- 2L
design <- lapply(0:(n-1), function(i) lapply(0:(q-1), function(j)
  matrix(c(1+.1*i, .2, .3, 1+.1*j, .5, .4), nrow=3, byrow=TRUE)))
responses <- lapply(0:(n-1), function(i) lapply(0:(q-1), function(j)
  c(.5+i, -.2+j, .3+i-j)))
D <- matrix(c(1,-1,-1,1), nrow=2)
index1 <- t(combn(n, 2))
index2 <- t(combn(q, 2))
V1 <- matrix(0:17, nrow=6, byrow=TRUE)/20-.2
V2 <- matrix(0:17, nrow=6, byrow=TRUE)/30+.1
Lambda1 <- matrix(sin(0:17), nrow=6, byrow=TRUE)/10
Lambda2 <- matrix(cos(0:17), nrow=6, byrow=TRUE)/10
system <- pf$inv_UTY_cal(design, responses, D, n, q, p, .3, 1.2)
beta <- pf$update_Beta(system$inv, system$UTY, index1, index2,
                      V1, V2, Lambda1, Lambda2, n, q, p, 1.2)
weak_state <- pf$biclustr_admm(system,design,responses,D,
  pf$Beta_ini_cal(design,responses,D,n,q,p,.3),n,q,p,.3,.4,1.2,3,3,1e-12,1e-12)
state <- pf$biclustr_admm(system,design,responses,D,
  pf$Beta_ini_cal(design,responses,D,n,q,p,.3),n,q,p,.3,3,1.2,3,3,1e-12,1e-12)

local <- new.env(parent = .GlobalEnv)
sys.source(files[["local_prox"]], envir=local)
sys.source(files[["local_fit"]], envir=local)
# Extract only the two original nested update helpers; never call LFC.fit.
for (statement in as.list(body(local$LFC.fit))[-1]) {
  if (is.call(statement) && identical(statement[[1]], as.name("<-")) &&
      as.character(statement[[2]]) %in% c("update_Beta", "assign_center_label"))
    eval(statement, envir=local)
}
grams <- list(matrix(c(2,.1,.1,1.1),2), matrix(c(1.7,.3,.3,2),2))
zty <- list(c(.2,-.1),c(.5,.4))
local_beta <- local$update_Beta(zty, grams,
  matrix(c(.5,-.2,1,.7),2), matrix(c(0,0,1.5,1.2),2), D,
  3, .2, .3, .1, 1, 1)

sparse <- new.env(parent=.GlobalEnv)
sys.source(files[["sparse"]], envir=sparse)
data <- matrix(c(0,0,0,0, .1,.2,0,.3, .2,.1,.1,.2,
                 2,4,1,3, 2.1,4.1,1.2,3.1, 1.9,3.9,.9,2.9),
               ncol=4, byrow=TRUE)
labels <- c(1,1,1,2,2,2)
between <- sparse$GetWCSS(data, labels)$bcss.perfeature
# Explicit fixed workload with shared assignments, not the broken R while loop.
for (iteration in 1:7) {
  weights <- sparse$GetOptimalW(between, sort(between)[2])
  between <- sparse$GetWCSS(data, labels)$bcss.perfeature
}
objective <- sum(weights*between)
stopifnot(all(is.finite(c(beta,local_beta,weights,objective))))
numbers <- function(x) paste(format(as.double(x),digits=17,scientific=TRUE,trim=TRUE),collapse=",")
hashes <- tools::md5sum(files)
payload <- c("{",
  '  "description": "Original R tiny kernels; no full model or timing run",',
  paste0('  "pf_beta": [',numbers(beta),'], '),
  paste0('  "pf_weak_state_beta": [',numbers(weak_state$Beta),'], '),
  paste0('  "pf_weak_state_iterations": ',weak_state$iter-1,','),
  paste0('  "pf_state_beta": [',numbers(state$Beta),'], '),
  paste0('  "pf_state_V1": [',numbers(state$V1),'], '),
  paste0('  "pf_state_V2": [',numbers(state$V2),'], '),
  paste0('  "pf_state_Lambda1": [',numbers(state$Lambda1),'], '),
  paste0('  "pf_state_Lambda2": [',numbers(state$Lambda2),'], '),
  paste0('  "pf_state_iterations": ',state$iter-1,','),
  paste0('  "local_beta_column_major": [',numbers(local_beta),'], '),
  paste0('  "sparse_weights": [',numbers(weights),'], '),
  paste0('  "sparse_objective": ',numbers(objective),','),
  '  "sparse_fixed_updates": 7,',
  paste0('  "source_md5": {',paste(sprintf('"%s":"%s"',names(paths),hashes),collapse=","),'}'),
  "}")
writeLines(payload, output, useBytes=TRUE)
cat("Wrote original R kernel references:", output, "\n")
