import numpy as np
from scipy.optimize import minimize
from scipy.linalg import sqrtm


def weighted_norm(x, A):
    return np.sqrt(np.dot(x, np.dot(A, x)))


def gaussian_sample_ellipsoid(center, design, radius):
    dim = len(center)
    sample = np.random.normal(0, 1, (dim,))
    res = np.real_if_close(center + np.linalg.solve(sqrtm(design), sample) * radius)
    return res


def mat_norm(vec, matrix):
    return np.sqrt(np.dot(vec, np.dot(matrix, vec)))

def sigmoid(x):
    x = np.real(x)
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)

    pos_mask = x >= 0
    out[pos_mask] = 1 / (1 + np.exp(-x[pos_mask]))

    neg_mask = ~pos_mask
    exp_x = np.exp(x[neg_mask])
    out[neg_mask] = exp_x / (1 + exp_x)

    return out


def dsigmoid(x):
    sig = sigmoid(x)
    return sig * (1.0 - sig)

def log_loss_glm(theta, X, Y, lmbda, model):
    if model == 'Logistic':
        coeff = np.clip(sigmoid(np.dot(X, theta)), 1e-12, 1-1e-12)
        return - np.sum(Y * np.log(coeff) + (1 - Y) * np.log(1 - coeff)) + lmbda * np.sum(np.square(theta))
    elif model == 'Poisson':
        linear_pred = np.dot(X, theta)
        return - np.sum(Y * linear_pred - np.exp(linear_pred)) + lmbda * np.sum(np.square(theta))
    else:
        raise ValueError("Unknown model type. Supported models are 'Logistic' and 'Poisson'.")


def grad_log_loss_glm(theta, X, Y, lmbda, model):
    if model == 'Logistic':
        return - np.dot(Y, X) + np.dot(sigmoid(np.dot(X, theta)), X) + lmbda * theta

def hess_log_loss_glm(theta, X, Y, lmbda, model):
    if model == 'Logistic':
        return np.sum([dsigmoid(np.dot(theta, x)) * np.outer(x, x) for x in X], axis=0) + lmbda*np.eye(theta.shape[0])


def solve_glm_mle(theta_prev, X, Y, lmbda, model):
    # res = minimize(log_loss_glm, theta_prev,\
    #                jac=grad_log_loss_glm, hess=hess_log_loss_glm, \
    #                 args=(X, Y, lmbda, model), method='Newton-CG')
    res = minimize(log_loss_glm, theta_prev, args=(X, Y, lmbda, model))
    # if not res.success:
    #     print(res.message)

    theta_hat, succ_flag = res.x, res.success
    return theta_hat, succ_flag