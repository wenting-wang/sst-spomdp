import numpy as np

class HDBM:
    # 1. 初始化加入 w_err
    def __init__(self, alpha=0.85, w_err=2.0, a0=0.833, b0=0.167, omega=5.0, gamma=2.0):
        self.alpha = alpha
        self.w_err = w_err  # SE 带来的额外惩罚权重
        self.a0 = a0
        self.b0 = b0
        self.omega = omega
        self.gamma = gamma

        # 内部状态初始化
        self.a = self.a0
        self.b = self.b0
        self.run_length = 0
        
        self.hazard_values = np.array([
            0.07252758, 0.14257722, 0.18957347, 0.22732497, 0.25946473, 
            0.28769288, 0.31298041, 0.33594786, 0.35702204, 0.37651227, 
            0.39465164, 0.41162125, 0.42756525, 0.44260074, 0.45682439, 
            0.47031717, 0.48314776, 0.49537495, 0.50704962, 0.51821611
        ])

    def _get_hazard(self):
        idx = min(self.run_length, len(self.hazard_values) - 1)
        return self.hazard_values[idx]

    # 2. 核心：改为单步更新，接收 prev_outcome
    def step(self, trial_type, prev_outcome):
        """
        trial_type: 0 for Go, 1 for Stop (当前 trial 的类型，用来决定 run_length)
        prev_outcome: 'GS', 'GE', 'GM', 'SS', 'SE' (上一个 trial 的结果，用来决定贝叶斯更新)
        """
        # ==========================================
        # 阶段 A：根据上一次的结果，更新当前的先验 (Belief Update)
        # ==========================================
        if prev_outcome in ['GS']:
            self.a = (1.0 - self.alpha) * self.a0 + self.alpha * (self.a + 1.0)
            self.b = (1.0 - self.alpha) * self.b0 + self.alpha * self.b
        elif prev_outcome in ['GE', 'GM']:
            # Go 失败，可能需要更多的试探，这里暂时给标准权重，或者也可以乘以 w_err
            self.a = (1.0 - self.alpha) * self.a0 + self.alpha * (self.a + 1.0) 
            self.b = (1.0 - self.alpha) * self.b0 + self.alpha * self.b
        elif prev_outcome == 'SS':
            self.a = (1.0 - self.alpha) * self.a0 + self.alpha * self.a
            self.b = (1.0 - self.alpha) * self.b0 + self.alpha * (self.b + 1.0)
        elif prev_outcome == 'SE':
            # Stop 失败！赋予更高的证据权重 w_err，导致 p(stop) 飙升
            self.a = (1.0 - self.alpha) * self.a0 + self.alpha * self.a
            self.b = (1.0 - self.alpha) * self.b0 + self.alpha * np.maximum(0.0, self.b + self.w_err)
        
        # ==========================================
        # 阶段 B：融合当前的主观风险，输出 p(stop)
        # ==========================================
        Er = self.b / (self.a + self.b)
        Er_clip = np.clip(Er, 1e-6, 1.0 - 1e-6)
        prior_logit = np.log(Er_clip / (1.0 - Er_clip))
        
        h_obj = self._get_hazard()
        h_subj = h_obj ** self.gamma
        
        posterior_logit = prior_logit + self.omega * h_subj
        r_final = 1.0 / (1.0 + np.exp(-posterior_logit))

        # ==========================================
        # 阶段 C：更新 run_length 准备给下一次用
        # ==========================================
        if trial_type == 0:  
            self.run_length += 1
        else:           
            self.run_length = 0  

        return r_final