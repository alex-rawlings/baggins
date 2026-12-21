/*
Bayesian one-way ANOVA
----------------------
Hierarchical model for comparing the means of N_groups samples, each of which
may contain a different number of observations.

Observations are modelled with a Student-t likelihood (robust to outliers),
with a group-specific location theta[k] and a group-specific scale sigma[k]
(i.e. no assumption of equal variances). Both the group locations and the
group log-scales are partially pooled.

If positive = 1 the model is instead fit to log(y), which is appropriate for
strictly-positive quantities (e.g. timescales). The group locations theta are
then the geometric means (the medians) of each group, and all predictions are
strictly positive. The scales tau and sigma remain on the log(y) scale.

All sampling is done on standardised data, y_std = (y_t - mean(y_t)) / sd(y_t),
where y_t is y or log(y), so the priors are weakly informative irrespective of
the units of y. Quantities on the original data scale are recovered in the
generated quantities block.
*/

data {
    int<lower=1> N_obs;                                  // total number of observations
    int<lower=2> N_groups;                               // number of groups (samples)
    array[N_obs] int<lower=1, upper=N_groups> group;     // group index of each observation
    vector[N_obs] y;                                     // observations
    int<lower=0, upper=1> positive;                      // fit log(y)?

    // OOS points
    int<lower=1> N_OOS;                                  // number of prediction points
    array[N_OOS] int<lower=1, upper=N_groups> group_OOS; // group index of each prediction
}

transformed data {
    vector[N_obs] y_t;
    if (positive) {
        if (min(y) <= 0) {
            reject("All observations must be positive if positive = 1!");
        }
        y_t = log(y);
    } else {
        y_t = y;
    }
    real y_loc = mean(y_t);
    real y_scale = sd(y_t);
    vector[N_obs] y_std = (y_t - y_loc) / y_scale;
}

parameters {
    // group locations (non-centred)
    real mu_std;                        // population mean of the group means
    real<lower=0> tau_std;              // between-group standard deviation
    vector[N_groups] z;                 // standardised group offsets

    // group scales (non-centred, on log scale)
    real log_sigma_mu;                  // population mean of log(sigma)
    real<lower=0> log_sigma_tau;        // between-group spread of log(sigma)
    vector[N_groups] log_sigma_z;       // standardised log(sigma) offsets

    // tail heaviness
    real<lower=1> nu;                   // degrees of freedom
}

transformed parameters {
    vector[N_groups] theta_std = mu_std + tau_std * z;
    vector[N_groups] sigma_std = exp(log_sigma_mu + log_sigma_tau * log_sigma_z);

    // the order here must match the order of the latent quantities in the
    // Python class
    array[7] real lprior;
    lprior[1] = normal_lpdf(mu_std | 0, 3);
    lprior[2] = normal_lpdf(tau_std | 0, 3);
    lprior[3] = std_normal_lpdf(z);
    lprior[4] = normal_lpdf(log_sigma_mu | 0, 3);
    lprior[5] = normal_lpdf(log_sigma_tau | 0, 3);
    lprior[6] = std_normal_lpdf(log_sigma_z);
    lprior[7] = gamma_lpdf(nu | 2, 0.5);
}

model {
    target += sum(lprior);
    target += student_t_lpdf(y_std | nu, theta_std[group], sigma_std[group]);
}

generated quantities {
    // latent quantities on the original data scale (tau and sigma are on the
    // log(y) scale if positive = 1)
    real mu = positive ? exp(y_loc + y_scale * mu_std) : y_loc + y_scale * mu_std;
    real tau = y_scale * tau_std;
    vector[N_groups] theta = positive ? exp(y_loc + y_scale * theta_std) : y_loc + y_scale * theta_std;
    vector[N_groups] sigma = y_scale * sigma_std;
    // finite-population standard deviation of the group means: zero if all
    // group means are identical
    real sigma_theta = sd(theta);
    // deviation of each group mean from the average of the group means
    vector[N_groups] delta = theta - mean(theta);

    // In-sample posterior predictive
    vector[N_obs] y_posterior;
    vector[N_obs] log_lik;

    // Out-of-sample predictions
    vector[N_OOS] y_OOS;

    for (i in 1:N_obs) {
        real yt = y_loc + y_scale * student_t_rng(nu, theta_std[group[i]], sigma_std[group[i]]);
        y_posterior[i] = positive ? exp(yt) : yt;
        // Jacobian terms give the log-likelihood in the original units of y
        log_lik[i] = student_t_lpdf(y_std[i] | nu, theta_std[group[i]], sigma_std[group[i]]) - log(y_scale);
        if (positive) {
            log_lik[i] -= y_t[i];
        }
    }
    for (i in 1:N_OOS) {
        real yt = y_loc + y_scale * student_t_rng(nu, theta_std[group_OOS[i]], sigma_std[group_OOS[i]]);
        y_OOS[i] = positive ? exp(yt) : yt;
    }
}
