# GP modeling and data acquisition ##############################################

# install and load packages
pack = TRUE

if (pack == TRUE) {
  # 1. Create personal library if missing
  user_lib <- "~/Rlibs"
  if (!dir.exists(user_lib)) dir.create(user_lib, recursive = TRUE)
  .libPaths(c(user_lib, .libPaths()))
  # 2. Packages you want
  packages <- c("kergp", "mvtnorm", "tidyverse", "ggplot2",
                "foreach", "doParallel", "scoringRules")
  # 3. Install Bioconductor/CRAN manager if not present
  if (!requireNamespace("BiocManager", quietly = TRUE)) {
    install.packages("BiocManager", repos = "https://cloud.r-project.org")
  }
  # 4. Install each package if missing
  installed <- rownames(installed.packages())
  for (p in packages) {
    if (!(p %in% installed)) {
      tryCatch(
        install.packages(p, dependencies = TRUE, repos = "https://cloud.r-project.org"),
        error = function(e) {
          message(sprintf("Could not install %s: %s", p, e$message))
        }
      )
    }
  }
  # 5. Load all packages
  lapply(packages, require, character.only = TRUE)    }


if(pack == FALSE){
  library(foreach)
  library(doParallel)
  library(mvtnorm)
  library(scoringRules)
  library(cubature)  
  library(kergp)}


### FUNCTIONS ###

# GP model ######################################################################
# tanimoto kernel
ker.tanimoto <- function(x1, x2, par) {
  #x1,x2: input vectors
  #par: parameters. Here par = c(sigma^2)
  scalar.prod <-  sum(x1*x2)
  norm2.x1 <- sum(x1^2) #squared norm of x1
  norm2.x2 <- sum(x2^2) #squared norm of x2
  d1 <- scalar.prod / (norm2.x1 + norm2.x2 - scalar.prod)
  K <- par[1]*d1
  attr(K, "gradient") <- c(sigma2 <- d1) #gradient w.r.t. sigma^2
  return(K)    }

# fit GP model
fitGP <- function(formula, train, cov, obs_noise, obs_varNoiseIni, obs_varNoiseLower){
  fit <- try(gp(formula=formula, data=train, cov=cov, 
                noise=obs_noise,
                varNoiseLower=obs_varNoiseLower, varNoiseUpper=obs_varNoiseUpper,
                optimFun = "stats::optim",
                optimMethod="L-BFGS-B", checkNames=FALSE))
  if(is.character(fit)){  # in case fitting does not converge
    fit <- try(gp(formula = formula, 
                  data = train, cov=cov, noise=obs_noise,
                  varNoiseLower=obs_varNoiseLower, varNoiseUpper=obs_varNoiseUpper,
                  optimFun = "nloptr::nloptr",
                  opts=list(xrel_tol=1e-4)))  }
  return(fit)  }


# function evolving from initial design ###########################################

GPevolve <- function(sequential, test_ind, data, nr_seq, k1 = 33){
  
  set.seed(test_ind) # make sure to use same seed for the repetitions across the strategies
  
  # take out validation set for final testing 
  shuffle_index <- sample(seq(nrow(data)), replace=FALSE)
  first_i <- shuffle_index[1:nr_validate]
  test_fin <- data[first_i, ]
  data <- data[-first_i, ]
  
  # initial training data
  shuffle_index <- sample(seq(nrow(data)), replace=FALSE)
  first_i <- shuffle_index[1:nr_train]
  train <- data[first_i, ]
  test <- data[-first_i, ]
  
  # set up result frame
  results <- data.frame(row.names = 1:nr_seq)
  results$RMSE <- NA
  results$CRPS <- NA
  results$twCRPS1 <- NA
  results$twCRPS2 <- NA 
  if(vers == 'syn'){
    results$RMSElevel <- NA
    results$RMSElevel1 <- NA
    results$TP <- NA
    results$TN <- NA
    results$FP <- NA
    results$FN <- NA    }
  
  for(it in 1:nr_seq){
    
    # fit the GP model
    fit <- fitGP(formula, train, cov, obs_noise, obs_varNoiseIni, obs_varNoiseLower)
    if(is.character(fit)){ stop("GP fitting failed. Stopping script.") }
    
    # sequential data acquisition
    # predict for candidate set
    pred_results <- predict(object=fit, newdata = test)
    pred_mean <- pred_results$mean
    pred_sd <- pred_results$sd
    pred_sd_df <- as.data.frame(pred_sd)
    pred_tau2 <- fit$varNoise
    exc_prob <- pnorm((pred_mean - T)/pred_sd)
    
    # random
    if(sequential == 'Random'){new_i <- sample(seq(nrow(test)), replace=FALSE)[1]}
    train <- rbind(train, test[new_i, ])
    test <- test[-c(new_i), ] 
  }
  return(results)
}


# run the acquisition ###########################################################

vers <- 'syn'  # syn' or 'ori' dataset

# load data
if(vers == 'syn'){data <- read.csv("Data/data_syn.csv")
  data[, 1:ncol(data)] <- lapply(data[, 1:ncol(data)], as.numeric)
  colnames(data) <- c(paste0 ("x", seq(ncol(data)-2)), 'response', 'response_clean')
  nvar <- ncol(data)-2 }

# specifications
nr_validate <- 100 # validation molecules 
nr_tests <- 100 # repetitions
pppr <- 0.8 # for the threshold
T <- quantile(data$response, probs=pppr) # threshold excursion set
nr_train <- 30 # initial training molecules
nr_seq <- 50 # added molecules

# acquisition strategies
seq_str <- c('Random')

# ordinary kriging with noise
formula <- as.formula("response~1") 
# obs noise fixed (syn) or estimated (ori)
if(vers == 'syn'){
  obs_noise <- TRUE
  obs_varNoiseLower <- 77.46
  obs_varNoiseUpper <- 77.46 
  obs_varNoiseIni <- 77.46 }
  
# Tanimoto kernel
cov <- covMan(kernel = ker.tanimoto, hasGrad=TRUE, d=nvar,
                       label = "Tanimoto kernel", parNames=c("sigma2"), 
                       par = c(sigma2=100), parLower =c(sigma2=0), parUpper=c(sigma2=Inf))



registerDoParallel(cores=length(seq_str))
foreach(ss = 1:length(seq_str))%dopar%{
  sequential = seq_str[ss]
  for(r in 91:nr_tests){
  debug(GPevolve)
  xx <- GPevolve(sequential, test_ind = r, data, nr_seq, k1 = 33)
  write.csv(xx, file=paste(sequential, vers, nr_train, nr_validate, r, 'results.txt', sep='_'), row.names = FALSE)   
}  }


