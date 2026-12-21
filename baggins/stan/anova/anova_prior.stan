/*
Prior model for the Bayesian one-way ANOVA (see anova.stan).
The priors here must match those in anova.stan.
*/

functions {
    #include ../custom_rngs.stan
}

data {
    int<lower=1> N_obs;                                  // total number of observations
    int<lower=2> N_groups;                               // number of groups (samples)
    array[N_obs] int<lower=1, upper=N_groups> group;     // group index of each observation
    vector[N_obs] y;                                     // observations
    int<lower=0, upper=1> positive;                      // fit log(y)?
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
}

generated quantities {
    // prior distributions (standardised scale)
    real mu_std = normal_rng(0, 1);
    real tau_std = lower_trunc_normal_rng(0, 1, 0);
    vector[N_groups] z = to_vector(normal_rng(rep_vector(0, N_groups), 1));
    real log_sigma_mu = normal_rng(0, 1);
    real log_sigma_tau = lower_trunc_normal_rng(0, 0.5, 0);
    vector[N_groups] log_sigma_z = to_vector(normal_rng(rep_vector(0, N_groups), 1));
    // gamma(2, 0.1) truncated to nu >= 1
    real nu = gamma_rng(2, 0.1);
    while (nu < 1) {
        nu = gamma_rng(2, 0.1);
    }

    // transformed parameters
    vector[N_groups] theta_std = mu_std + tau_std * z;
    vector[N_groups] sigma_std = exp(log_sigma_mu + log_sigma_tau * log_sigma_z);

    // latent quantities on the original data scale
    real mu = positive ? exp(y_loc + y_scale * mu_std) : y_loc + y_scale * mu_std;
    real tau = y_scale * tau_std;
    vector[N_groups] theta = positive ? exp(y_loc + y_scale * theta_std) : y_loc + y_scale * theta_std;
    vector[N_groups] sigma = y_scale * sigma_std;
    real sigma_theta = sd(theta);
    vector[N_groups] delta = theta - mean(theta);

    // prior predictive
    vector[N_obs] y_prior;
    for (i in 1:N_obs) {
        real yt = y_loc + y_scale * student_t_rng(nu, theta_std[group[i]], sigma_std[group[i]]);
        y_prior[i] = positive ? exp(yt) : yt;
    }
}
