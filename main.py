import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.gaussian_process import GaussianProcessRegressor as GPR
from sklearn.gaussian_process.kernels import Kernel, Hyperparameter, WhiteKernel
import plotly.graph_objects as go


class TanimotoKernel(Kernel):
    """
    Tanimoto kernel for Gaussian Processes.

        Parameters
        ----------
        sigma2 : float, default=100.0
            Signal variance of the kernel.
        
        sigma2_bounds : tuple of float, default=(1e-5, 1e5)
            Lower and upper bounds for ``sigma2`` during hyperparameter optimization.
    """
    def __init__(self, sigma2: float =100.0, sigma2_bounds=(1e-5, 1e5)):
        self.sigma2 = sigma2
        self.sigma2_bounds = sigma2_bounds

    @property
    def hyperparameter_sigma2(self):
        return Hyperparameter("sigma2", "numeric", self.sigma2_bounds)

    def __call__(self, X, Y=None, eval_gradient=False):
        """
        Evaluate the Tanimoto kernel between X and Y.

                Parameters
                ----------
                X : ndarray of shape (n_samples_X, n_features)
                    Left argument of the returned kernel matrix.
                Y : ndarray of shape (n_samples_Y, n_features), default=None
                    Right argument of the returned kernel matrix. If ``None``, the kernel
                    is evaluated between ``X`` and itself.
                eval_gradient : bool, default=False
                    Determines whether the gradient with respect to the log-transformed
                    hyperparameter ``log(sigma2)`` is computed. Only supported when ``Y is None``.

                Returns
                -------
                K : ndarray of shape (n_samples_X, n_samples_Y)
                    Kernel covariance matrix :math:`k(X, Y)`.
                K_gradient : ndarray of shape (n_samples_X, n_samples_X, 1), optional
                    Gradient of the kernel matrix with respect to ``log(sigma2)``.
                    Only returned when ``eval_gradient=True``.
        """
        X = np.asarray(X)
        Y = X if Y is None else np.asarray(Y)

        if eval_gradient and Y is not X:
            raise ValueError("Gradient can only be evaluated when Y is None.")

        norm_X = np.sum(X**2, axis=1)
        norm_Y = np.sum(Y**2, axis=1)
        products = X @ Y.T

        denominator = (norm_X[:, None] + norm_Y[None, :] - products)

        similarity = np.zeros_like(products, dtype=float)
        np.divide( products, denominator, out=similarity, where=denominator != 0)

        both_zero = ((norm_X[:, None] == 0) & (norm_Y[None, :] == 0))

        similarity[both_zero] = 1.0

        covariance = self.sigma2 * similarity

        if eval_gradient:
            # Derivative with respect to log(sigma2)
            return covariance, covariance[:, :, None]

        return covariance

    def diag(self, X):
        return np.full(X.shape[0], self.sigma2)

    def is_stationary(self):
        return False

def SyncGenerator(x, y, noise_var, name):
    df_syn = pd.DataFrame(x).copy()
    df_syn.columns = [f"x{i}" for i in range(1, df_syn.shape[1] + 1)]
    noise = np.random.normal(loc=0, scale=np.sqrt(noise_var) ,size=df_syn.shape[0])
    df_syn["response"] = y + noise
    df_syn.to_csv(f"{name}.csv", index=False)



def main():
    path = "./Data/data.csv"
    data = pd.read_csv(path, index_col=0)
    data = data.apply(pd.to_numeric)

    x_train = data.drop(columns=["response"]).to_numpy() 
    y_train = data["response"].to_numpy() 

    tan_kernel = (TanimotoKernel(sigma2=100.0, sigma2_bounds=(1e-5, 1e5)) + 
                  WhiteKernel(noise_level=20.0,noise_level_bounds=(1e-10, 1e5)))

    GP_tan = GPR(kernel= tan_kernel, 
                 optimizer= "fmin_l_bfgs_b",
                 normalize_y= True)
    
    GP_tan.fit(X=x_train, y=y_train)

    # '''
    # Here we just gonna declare the variable/values that we might need
    # '''
    pred_mean, pred_cov = GP_tan.predict(x_train, return_cov=True)
    pred_std = np.sqrt(np.diag(pred_cov))    
    noise_variance = GP_tan.kernel_.k2.noise_level

    SyncGenerator(x_train, pred_mean, noise_variance, "synthetic_data")


    '''
    q-th percentile to determine the treshold for the excursion set
    '''
    q = 0.8 
    treshhold_response = np.quantile(y_train, q=q)
    print(treshhold_response)

    # '''
    # (expected) VoI
    # '''
    # gain = 5000
    # cost = 50
    # E_d0 = 0
    # E_d1 = gain

    # right = max(0, 1)


    
if __name__ == "__main__": 
    main()