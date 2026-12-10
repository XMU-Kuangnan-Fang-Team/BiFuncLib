# Local fixture generation only: fixed coefficients/groups, no LBM model fit.
# Usage: Rscript generate_lbm_alignment.R <original-funLBM-R-directory> <output.json>
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==2L)
suppressPackageStartupMessages(library(fda))
stopifnot(requireNamespace("jsonlite",quietly=TRUE))
env <- new.env(parent=.GlobalEnv)
for (name in c("mypca.fd.R","cattell.R","estep.Z.cost.R","estep.W.cost.R",
               "estep.lik.cost.R","estep.Z.R","estep.W.R","compute.CompleteLikelihood.R"))
  sys.source(file.path(args[[1]],name),envir=env)
C <- matrix(c(1,4,2,-2,3, 0,2,-4,1,5, 3,-2,1,5,-1, 2,0,4,-3,1,
              -3,1,2,0,4, 5,-1,0,2,-4, 1,3,-2,4,0, 2,-4,5,1,3),nrow=5)/7
b <- create.fourier.basis(c(0,1),5)
pca <- env$mypca.fd(fd(C,b))
spline <- create.bspline.basis(c(0,1),5,norder=4)
breaks <- sort(unique(c(0,spline$params,1)))
W <- matrix(0,5,5)
for(i in 1:5) for(j in 1:5) for(k in seq_len(length(breaks)-1))
  W[i,j] <- W[i,j] + integrate(function(t)
    eval.basis(t,spline)[,i]*eval.basis(t,spline)[,j],
    breaks[k],breaks[k+1],rel.tol=1e-12,abs.tol=1e-13)$value
X <- array(((1:48*17)%%23-11)/7+sin(1:48),c(4,4,3))
Z <- Wgroup <- matrix(c(1,1,0,0,0,0,1,1),4,2)
b3 <- create.fourier.basis(c(0,1),3)
mu <- array(0,c(2,2,3));a <- bvar <- d <- matrix(0,2,2)
Q <- Wmat <- rep(list(list()),2)
projectors <- rep(list(list()),2)
for(k in 1:2) for(l in 1:2) {
  x <- apply(X[Z[,k]==1,Wgroup[,l]==1,],3,cbind)
  dc <- env$mypca.fd(fd(t(x),b3))
  mu[k,l,] <- colMeans(x);d[k,l] <- env$cattell(dc$values)
  a[k,l] <- mean(dc$values[1:d[k,l]])
  bvar[k,l] <- mean(dc$values[(d[k,l]+1):length(dc$values)])
  Q[[k]][[l]] <- dc$U[,1:d[k,l],drop=FALSE]
  Wmat[[k]][[l]] <- dc$Wmat
  projectors[[k]][[l]] <- Q[[k]][[l]]%*%t(Q[[k]][[l]])
}
Pz <- env$estep.Z(X,c(.5,.5),c(.5,.5),mu,a,bvar,d,Q,Wgroup,Wmat)
Pw <- env$estep.W(X,c(.5,.5),c(.5,.5),mu,a,bvar,d,Q,Z,Wmat)
lik <- env$compute.CompleteLikelihood(X,c(.5,.5),c(.5,.5),mu,a,bvar,d,Q,Z,Wgroup,Wmat)
out <- list(coefficients=C,pca=list(values=pca$values,U=pca$U,W=pca$Wmat,
           scores=pca$scores,mean=pca$meanfd$coefs,d=env$cattell(pca$values)),
           spline_gram=W,fixed_state=list(X_flat=as.vector(X),shape=dim(X),
           Z=Z,W=Wgroup,mu=mu,a=a,b=bvar,d=d,projectors=projectors,Pz=Pz,Pw=Pw,lik=lik))
jsonlite::write_json(out,args[[2]],digits=17,pretty=TRUE,auto_unbox=TRUE)
cat("Generated deterministic PCA/Gram/fixed-group E-step fixtures; no model fit.\n")
