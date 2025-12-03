import numpy as np
from glbexp.utils.utils import sigmoid
from scipy.optimize import minimize, NonlinearConstraint
import warnings
warnings.filterwarnings("error", category=RuntimeWarning)

class OFUGLB:
    def __init__(self, arm_set, kappa, R, S, model, T, delta, scaling = 1.0, lazy_update_fr=1, plot_confidence=False, N_confidence=500):
        self.name = 'OFUGLB (Lee et al. 2024)'
        self.param_norm_ub = S
        self.arm_norm_ub = 1.0
        self.dim = arm_set[0].shape[0]
        self.failure_level = delta
        self.lazy_update_fr = lazy_update_fr
        self.model = model
        
        # Set model-specific constants and clipping values
        if self.model == 'Logistic':
            self.L = 0.25
            self.clip_low = 1e-12
            self.clip_high = 1 - 1e-12
        elif self.model == 'Poisson':
            self.L = np.exp(self.param_norm_ub)
            self.clip_low = -50  # To prevent underflow in exp
            self.clip_high = 50   # To prevent overflow in exp
            
        # initialize learning attributes
        self.theta_hat = np.random.normal(0, 1, (self.dim,))
        self.ctr = 0
        self.ucb_bonus = 0
        self.loss_hat = 0
        # containers
        self.a_t = -1
        self.arm_set = arm_set
        self.arms = []
        self.rewards = []
        self.regret_arr = []
        self.plot = plot_confidence
        self.N = N_confidence
        self.T = T
        self.scaling = scaling
        
    def reset(self):
        """Resets the underlying learning algorithm"""
        self.theta_hat = np.random.normal(0, 1, (self.dim,))
        self.ctr = 0
        self.a_t = -1
        self.arms = []
        self.rewards = []
        self.regret_arr = []

    def update(self, reward, regret, next_arms):
        """Updates estimator."""
        self.arms.append(self.arm_set[self.a_t])
        self.rewards.append(reward)
        self.regret_arr.append(regret)

        # norm-constrained convex optim for MLE
        if self.ctr % self.lazy_update_fr == 0 or len(self.rewards) < 200:
            if self.model == 'Logistic':
                obj = lambda theta: self.logistic_loss(theta)
            elif self.model == 'Poisson':
                obj = lambda theta: self.poisson_loss(theta)
                
            cstrf_norm = lambda theta: np.linalg.norm(theta)
            constraint_norm = NonlinearConstraint(cstrf_norm, 0, self.param_norm_ub)
            opt = minimize(obj, x0=self.theta_hat, method='SLSQP', constraints=[constraint_norm])
            self.theta_hat = opt.x
            
        self.ctr += 1
        self.arm_set = next_arms

    def play_arm(self):
        self.update_ucb_bonus()
        self.loss_hat = self.compute_loss(self.theta_hat)
        self.a_t = np.argmax([self.compute_optimistic_reward(arm) for arm in self.arm_set])
        return self.a_t

    def update_ucb_bonus(self):
        if self.model == 'Logistic':
            Lt = (1 + self.param_norm_ub / 2) * (len(self.rewards) - 1)
        elif self.model == 'Poisson':
            Lt = np.exp(self.param_norm_ub) * len(self.rewards) + np.log(self.dim / self.failure_level)
        self.ucb_bonus = np.log(1 / self.failure_level) + self.dim * np.log(
            max(np.e, 2 * np.e * self.param_norm_ub * Lt / self.dim)) / self.scaling

    def compute_optimistic_reward(self, arm):
        if self.ctr == 0:
            return np.random.normal(0, 1)
            
        obj = lambda theta: -np.sum(arm * theta)
        cstrf = lambda theta: self.compute_loss(theta) - self.loss_hat
        cstrf_norm = lambda theta: np.linalg.norm(theta)
        constraint = NonlinearConstraint(cstrf, 0, self.ucb_bonus)
        constraint_norm = NonlinearConstraint(cstrf_norm, 0, self.param_norm_ub)
        opt = minimize(obj, x0=self.theta_hat, method='SLSQP', 
                        constraints=[constraint, constraint_norm])
        return np.sum(arm * opt.x)

    def logistic_loss(self, theta):
        """Computes the logistic negative log-likelihood at theta"""
        res = 0
        if len(self.rewards) > 0:
            coeffs = np.clip(sigmoid(np.dot(self.arms, theta)), self.clip_low, self.clip_high)
            res = -np.sum(np.array(self.rewards) * np.log(coeffs) + 
                         (1 - np.array(self.rewards)) * np.log(1 - coeffs))
        return res


    def poisson_loss(self, theta):
        """Computes the Poisson negative log-likelihood at theta"""
        res = 0
        if len(self.rewards) > 0:
            log_lambda = np.clip(np.dot(self.arms, theta), self.clip_low, self.clip_high)
            lambda_ = np.exp(log_lambda)
            res = np.sum(lambda_ - np.array(self.rewards) * log_lambda)
        return res

    def compute_loss(self, theta):
        """Generalized loss function that calls the appropriate model-specific loss"""
        if self.model == 'Logistic':
            return self.logistic_loss(theta)
        elif self.model == 'Poisson':
            return self.poisson_loss(theta)

    def compute_loss_seq(self, theta):
        """Sequential computation of loss for plotting purposes"""
        res = 0
        for s, r in enumerate(self.rewards):
            arm = self.arms[s].reshape((self.dim,1))
            if self.model == 'Logistic':
                mu_s = np.clip(sigmoid(np.tensordot(arm, theta, axes=([0], [0]))), 
                              self.clip_low, self.clip_high)
                if r == 0:
                    res += -(1 - r) * np.log(1 - mu_s)
                else:
                    res += -r * np.log(mu_s)
            elif self.model == 'Poisson':
                log_lambda = np.clip(np.tensordot(arm, theta, axes=([0], [0])), 
                                   self.clip_low, self.clip_high)
                res += np.exp(log_lambda) - r * log_lambda
        return res.squeeze()

    def mean_function(self, x, model):
        """Returns the mean function for the specified model with clipping"""
        if model == 'Logistic':
            return np.clip(sigmoid(x), self.clip_low, self.clip_high)
        elif model == 'Poisson':
            return np.exp(np.clip(x, self.clip_low, self.clip_high))