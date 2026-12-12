# Actual saemix 3.4 E-steps and M-steps with shared, keyed innovations.
suppressPackageStartupMessages(library(saemix))
stopifnot(packageVersion("saemix")=="3.4")
folder <- commandArgs(TRUE)[1]
dir.create(folder, recursive=TRUE, showWarnings=FALSE)
path <- function(s) file.path(folder,s)
read_draws <- function(prefix,cycles,seed) {
  file <- path(paste0(prefix,"draws.csv"))
  if(!file.exists(file)) {
    set.seed(seed)
    keys <- expand.grid(subject=1:2,chain=1:2,component=0:2,sweep=1:2,cycle=cycles)
    keys$kernel <- ifelse(keys$component==0,1,2)
    n <- nrow(keys)
    tape <- transform(keys,z1=rnorm(n),z2=rnorm(n),u=runif(n))
    tape$z2[tape$kernel==2] <- 0
    write.csv(tape,file,row.names=FALSE,quote=FALSE)
  }
  tape <- read.csv(file)
  stopifnot(nrow(tape)==144,!anyDuplicated(tape[,1:6]),all(tape$u>0 & tape$u<1),
            setequal(tape$cycle,cycles))
  tape
}
f <- function(psi,id,xidep) psi[id,1]+psi[id,2]*xidep[,1]
dat <- saemixData(name.data=data.frame(id=c(1,1,2,2),x=c(1,2,1,2),y=c(1,2,3,4)),
                  name.group="id",name.predictors="x",name.response="y",verbose=FALSE)
mod <- saemixModel(model=f,psi0=matrix(c(1,1),nrow=1,dimnames=list(NULL,c("a","b"))),
                   transform.par=c(1,1),covariance.model=diag(2),omega.init=diag(2),
                   error.model="constant",error.init=c(1,0),verbose=FALSE)
ctrl <- saemixControl(nb.chains=2,nbiter.saemix=c(4,6),nbiter.burn=1,nbiter.sa=2,
                      nbiter.mcmc=c(2,2,0,0),save=FALSE,save.graphs=FALSE,print=FALSE,
                      map=FALSE,fim=FALSE,ll.is=FALSE)
obj <- new(Class="SaemixObject", data=dat, model=mod, options=ctrl)
obj@options$nb.chains <- 2
a <- saemix:::initialiseMainAlgo(obj@data,obj@model,obj@options)
a$phiM[] <- 0
stopifnot(all(a$mean.phi==0),all(a$varList$domega2[,1]==0.5),a$Dargs$NM==4)
initial <- a
# Redirect only rnorm/runif in a local copy. No package or namespace changes.
step <- saemix:::estep
hooks <- new.env(parent=environment(step))
environment(step) <- hooks
selected <- function(fr){
  k <- fr$kiter
  sweep_number <- fr$u
  j <- if(exists("vk2",envir=fr,inherits=FALSE)) fr$vk2 else 0
  rows <- tape[tape$cycle==k & tape$sweep==sweep_number & tape$component==j,]
  stopifnot(nrow(rows)==4)
  rows[order(rows$chain,rows$subject),]
}
hooks$rnorm <- function(n) {
  rows <- selected(parent.frame())
  values <- if(rows$kernel[1]==1) c(rows$z1,rows$z2) else rows$z1
  stopifnot(length(values)==n)
  values
}
hooks$runif <- function(n) {
  fr <- parent.frame()
  rows <- selected(fr)
  stopifnot(n==4)
  lr <- if(rows$kernel[1]==1) -fr$deltau else -fr$deltu
  tr[[length(tr)+1]] <<- data.frame(rows[,1:6],before1=fr$etaM[,1],before2=fr$etaM[,2],
        proposed1=fr$etaMc[,1],proposed2=fr$etaMc[,2],log_ratio=lr,accepted=as.integer(log(rows$u)<lr))
  rows$u
}
for (full in c(FALSE,TRUE)) {
  prefix <- if(full) "phase_" else ""
  cycles <- if(full) 1:6 else 5:10
  tape <- read_draws(prefix,cycles,if(full) 72042 else 72041)
  a <- initial
  s <- list(statphi1=0,statphi2=0,statphi3=0,statrese=0)
  tr <- updates <- list()
  moment <- c(1,1)
  for(k in cycles) {
    e <- step(k,a$Uargs,a$Dargs,a$opt,a$mean.phi,a$varList,a$DYF,a$phiM)
    a$DYF <- e$DYF
    a$phiM <- e$phiM
    a$varList <- e$varList
    if(k==1) {
      # PMcore warms its hidden second moment while keeping Omega fixed.
      moment <- .9*moment + .1*colMeans(e$etaM^2)
    } else {
      r <- saemix:::mstep(k,a$Uargs,a$Dargs,a$opt,f,a$DYF,e$phiM,e$varList,
                          array(0,c(2,2,2)),a$betas,s)
      a$varList <- r$varList
      a$mean.phi <- r$mean.phi
      a$betas <- r$betas
      s <- r$suffStat
      if(k<=4) {
        # The comparison uses the R chains to compute the PMcore policy
        # independently. Use installed saemix updates unchanged from cycle 5.
        centered <- e$phiM - a$mean.phi[rep(1:2,2),,drop=FALSE]
        moment <- .9*moment + .1*colMeans(centered^2)
        a$varList$diag.omega[] <- moment
        diag(a$varList$omega) <- moment
      }
    }
    updates[[length(updates)+1]] <- data.frame(cycle=k,mu1=a$mean.phi[1,1],mu2=a$mean.phi[1,2],
        var1=a$varList$omega[1,1],var2=a$varList$omega[2,2],sigma=a$varList$pres[1],
        step1=a$varList$domega2[1,1],step2=a$varList$domega2[2,1])
  }
  stopifnot(length(tr)==36)
  write.csv(do.call(rbind,tr),path(paste0(prefix,"R_proposals.csv")),row.names=FALSE)
  write.csv(do.call(rbind,updates),path(paste0(prefix,"R_updates.csv")),row.names=FALSE)
}
