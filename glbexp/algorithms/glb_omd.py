import numpy as np
from numpy.linalg import pinv
from glbexp.utils.utils import sigmoid, mat_norm

class GLBOMD:
    def __init__(self, arm_set, kappa, R, S, model, delta, scaling = 1.0):
        self.name = 'GLB-OMD (Our work)'
        self.param_norm_ub = S
        self.arm_norm_ub = 1.0
        self.dim = arm_set[0].shape[0]
        self.failure_level = delta
        self.model = model
        if self.model == 'Logistic':
            self.concordance_para = 1
        elif self.model == 'Poisson':
            self.concordance_para = 1
            
        self.eta = 1 + self.param_norm_ub * self.concordance_para
        # self.r_lambda = 14 * self.dim * self.eta * self.concordance_para**2
        self.r_lambda = self.dim
        self.hessian_matrix = self.r_lambda * np.eye(self.dim)
        self.hessian_matrix_inv = pinv(self.hessian_matrix)
        self.theta = np.random.normal(0, 1, (self.dim,))
        self.term_a = - 2 * self.eta * np.log(self.failure_level)
        self.term_b = 0
        self.term_c = 4 * self.r_lambda * self.param_norm_ub**2 
        self.beta_t = np.sqrt(self.term_a + self.term_b + self.term_c)
        self.ctr = 0
        self.arm_set = arm_set
        self.arms = []
        self.regret_arr = []
        self.a_t = -1
        self.scaling = scaling
        
    def reset(self):
        self.hessian_matrix = self.r_lambda * np.eye(self.dim)
        self.hessian_matrix_inv = pinv(self.hessian_matrix)
        self.theta = np.random.normal(0, 1, (self.dim,))
        self.arms = []
        self.ctr = 0

    def update(self, reward, regret, arm_set):
        self.arms.append(self.arm_set[self.a_t])

        arm = self.arm_set[self.a_t]

        if self.model == 'Logistic':
            pred = sigmoid(np.dot(arm, self.theta))
            grad = (pred - reward) * arm
            hessian_update = pred * (1 - pred) * np.outer(arm, arm)
        elif self.model == 'Poisson':
            para = np.exp(np.dot(arm, self.theta))
            grad = (para - reward) * arm
            hessian_update = para * np.outer(arm, arm)

        # OMD update
        H_tilde = self.hessian_matrix + self.eta * hessian_update
        inv_H_tilde = pinv(H_tilde)
        theta_estimate = self.theta
        unprojected_update = theta_estimate - self.eta * np.dot(inv_H_tilde, grad)
        if np.linalg.norm(unprojected_update) > self.param_norm_ub:
            theta_estimate = self.param_norm_ub * unprojected_update / np.linalg.norm(unprojected_update)
            self.theta = theta_estimate
        else:
            self.theta = unprojected_update 

        if self.model == 'Logistic':
            pred_new = sigmoid(np.dot(arm, self.theta))
            hessian_update_new = pred_new * (1 - pred_new) * np.outer(arm, arm)
        elif self.model == 'Poisson':
            para_new = np.exp(np.dot(arm, self.theta))
            hessian_update_new = para_new * np.outer(arm, arm)

        self.hessian_matrix += hessian_update_new
        self.hessian_matrix_inv = pinv(self.hessian_matrix)
        
        self.ctr += 1
        self.regret_arr.append(regret)
        self.arm_set = arm_set

    def play_arm(self):
        self.update_beta_t()

        # arm = np.reshape(arm_set.argmax(self.compute_optimistic_reward), (-1,))
        # return arm

        self.a_t = np.argmax([self.compute_optimistic_reward(arm) for arm in self.arm_set])
        return self.a_t
    
    def update_beta_t(self):
        self.term_b = self.eta**2 * self.dim * np.log(1 + self.ctr / self.r_lambda) 
        self.beta_t = np.sqrt(self.term_a + self.term_b + self.term_c) / self.scaling

    def compute_optimistic_reward(self, arm):
        norm = mat_norm(arm, self.hessian_matrix_inv)
        pred_reward = np.sum(self.theta * arm)
        bonus = self.beta_t * norm
        return pred_reward + bonus