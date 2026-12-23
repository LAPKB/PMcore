name = remi_sparse
kind = ode
params = vol, slow, midstep, faststep, fastshare, midshare
covariates = infusionduration
states = dummy
outputs = logratio
dx(dummy) = 0
out(logratio) = ln((fastshare*((1-exp(-(slow+midstep+faststep)*min(time,infusionduration)))*exp(-(slow+midstep+faststep)*max(time-infusionduration,0))/(slow+midstep+faststep))+(1-fastshare)*(midshare*((1-exp(-(slow+midstep)*min(time,infusionduration)))*exp(-(slow+midstep)*max(time-infusionduration,0))/(slow+midstep))+(1-midshare)*((1-exp(-(slow)*min(time,infusionduration)))*exp(-(slow)*max(time-infusionduration,0))/(slow))))/vol)
