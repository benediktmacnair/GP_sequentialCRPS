import pandas as pd
import numpy as np
from sklearn.gaussian_process.kernels import Kernel, Hyperparameter
import plotly.graph_objects as go


def cov_matrix(x1, x2, cov_function):
    return np.array([[cov_function(a, b) for a in x1] for b in x2])

class SquaredExpoKernel:
    def __init__(self, var: float = 1, len: float = 1):
        self.var = var
        self.len = len

    def __call__(self, arg_1: np.ndarray, arg_2: np.ndarray) -> float:
        nom = np.linalg.norm(arg_1 - arg_2) ** 2
        denom = 2 * self.len**2
        return float(self.var * np.exp(-nom / denom))

class GP:
    def __init__(self,train_x, train_y, candidate_x, kernel, noise_var=0):
        self.train_x = train_x
        self.train_y = train_y
        self.candidate_x = candidate_x
        self.kernel=kernel
        self.noise_var=noise_var

    def prior(self, x_candidate, n_sample):
        x = np.asarray(x_candidate).reshape(-1, 1)

        '''
        we 'centralized' the mean to zero. But interesting to see the interaction
        '''
        # mean_val = np.mean(x_candidate)
        # mean = np.full(x_candidate.shape[0], mean_val, dtype=float)

        mean = np.zeros(len(x_candidate), dtype=float)

        cov = np.array(
            [[self.kernel(x_i,x_j) for x_j in x] for x_i in x]
        )

        prior_sample = np.random.multivariate_normal(mean, cov, n_sample)

        self._attr = {
            'x_candiate': x_candidate,
            'prior_mean': mean,
            'prior_cov_mat': cov,
            'prior_sample': prior_sample
        }

        return mean, cov, prior_sample


    def post_pred(self):
        x_star = self._attr['x_candiate']
        k_train_train_inv = np.linalg.inv(cov_matrix(self.train_x, self.train_x, self.kernel) + 
                                        (3e-7 + self.noise_var) * np.identity(len(self.train_x)))

        k_train_star = cov_matrix(self.train_x, x_star, self.kernel)
        k_star_star = cov_matrix(x_star, x_star, self.kernel)
        
        # posterior mean
        post_mean = np.dot(k_train_star, np.dot(k_train_train_inv, self.train_y))

        # posterior covariance
        post_cov = k_star_star - k_train_star @ (k_train_train_inv @ k_train_star.T)

        self._attr["post_mean"] = post_mean
        self._attr["post_cov"] = post_cov

        return post_mean, post_cov

    def plot_prior(self):
        fig = go.Figure()
        mean = self._attr['prior_mean']
        std = np.sqrt(np.diag(self._attr['prior_cov_mat']))

        for iter, y_i in enumerate(self._attr['prior_sample']):
            fig.add_trace(go.Scatter(
                x=self._attr['x_candiate'],
                y=y_i,
                mode="lines",
                name=f"Sample {iter + 1}",
                line=dict(dash="dash"),
            ))

        fig.add_trace(go.Scatter(
            x=np.concatenate([self._attr['x_candiate'], self._attr['x_candiate'][::-1]]),
            y=np.concatenate([mean + std, (mean - std)[::-1]]),
            fill="toself",
            fillcolor="rgba(0, 0, 0, 0.15)",
            line=dict(color="rgba(0,0,0,0)"),
            name="±1 standard deviation",
        ))

        fig.update_layout(
            title="Gaussian Process Prior",
            xaxis_title="x",
            yaxis_title="f(x)",
        )

        fig.show()

    
    def plot_posterior(self, n_sample=5):
        x_star = self._attr["x_candiate"]
        post_mean = self._attr["post_mean"]
        post_cov = self._attr["post_cov"]

        post_std = np.sqrt(np.maximum(np.diag(post_cov), 0.0))

        # Draw possible functions from the posterior
        post_samples = np.random.multivariate_normal(
            mean=post_mean,
            cov=post_cov + 1e-10 * np.eye(len(x_star)),
            size=n_sample,
        )

        fig = go.Figure()

        for i, sample in enumerate(post_samples):
            fig.add_trace(go.Scatter(
                x=x_star,
                y=sample,
                mode="lines",
                line=dict(dash="dash"),
                name=f"Posterior sample {i + 1}",
            ))

        # Uncertainty band
        fig.add_trace(go.Scatter(
            x=np.concatenate([x_star, x_star[::-1]]),
            y=np.concatenate([
                post_mean + post_std,
                (post_mean - post_std)[::-1],
            ]),
            fill="toself",
            fillcolor="rgba(0, 0, 0, 0.15)",
            line=dict(color="rgba(0, 0, 0, 0)"),
            name="±1 standard deviation",
        ))

        # Posterior mean
        fig.add_trace(go.Scatter(
            x=x_star,
            y=post_mean,
            mode="lines",
            line=dict(color="black", width=2),
            name="Posterior mean",
        ))

        # Observed data
        fig.add_trace(go.Scatter(
            x=self.train_x,
            y=self.train_y,
            mode="markers",
            marker=dict(color="red", size=8),
            name="Observations",
        ))

        fig.update_layout(
            title="Gaussian Process Posterior",
            xaxis_title="x",
            yaxis_title="f(x)",
        )

        fig.show()


def main():
    print('hallo world')
    
    rng = np.random.default_rng(4)

    n_obs = 2
    x_train = np.sort(rng.uniform(0, 5, size=n_obs))
    y_train = np.sort(rng.uniform(-2.5, 2.5, size=n_obs))
    # y_train = np.sin(x_train)

    x_star = np.linspace(0, 5, 100)

    gp = GP(kernel=SquaredExpoKernel(), train_x=x_train, train_y=y_train, candidate_x=x_star)
    mean, cov, y = gp.prior(x_star, n_sample= 5)
    gp.plot_prior()

    post_mean, post_cov = gp.post_pred() 
    print(post_cov.shape)
    gp.plot_posterior()


    
    
if __name__ == "__main__": 
    main()