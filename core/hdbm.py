import numpy as np

class HDBM:
    def __init__(self, alpha=0.85, rt_shift_ss=-2.0, rt_shift_se=5.0, a0=0.833, b0=0.167, omega=5.0, gamma=2.0):
        self.alpha = alpha
        self.rt_shift_ss = rt_shift_ss
        self.rt_shift_se = rt_shift_se
        self.a0 = a0
        self.b0 = b0
        self.omega = omega
        self.gamma = gamma

        self.a = self.a0
        self.b = self.b0
        self.run_length = 0
        self.current_rt_shift = 0.0  
        self._last_stop_shift = 0.0  # 新增：用于记忆 pos=1 时施加的扰动

        self.hazard_values = np.array([
            0.07252758, 0.14257722, 0.18957347, 0.22732497, 0.25946473, 
            0.28769288, 0.31298041, 0.33594786, 0.35702204, 0.37651227, 
            0.39465164, 0.41162125, 0.42756525, 0.44260074, 0.45682439, 
            0.47031717, 0.48314776, 0.49537495, 0.50704962, 0.51821611
        ])

    def _get_hazard(self):
        idx = min(self.run_length, len(self.hazard_values) - 1)
        return self.hazard_values[idx]

    def step(self, trial_type, prev_outcome):
        # 1. 贝叶斯信念更新 (维持不变)
        if prev_outcome in ['GS', 'GE', 'GM']:
            self.a = (1.0 - self.alpha) * self.a0 + self.alpha * (self.a + 1.0)
            self.b = (1.0 - self.alpha) * self.b0 + self.alpha * self.b
        elif prev_outcome in ['SS', 'SE']:
            self.a = (1.0 - self.alpha) * self.a0 + self.alpha * self.a
            self.b = (1.0 - self.alpha) * self.b0 + self.alpha * (self.b + 1.0)
        
        Er = self.b / (self.a + self.b)
        Er_clip = np.clip(Er, 1e-6, 1.0 - 1e-6)
        prior_logit = np.log(Er_clip / (1.0 - Er_clip))
        
        h_obj = self._get_hazard()
        h_subj = h_obj ** self.gamma
        
        posterior_logit = prior_logit + self.omega * h_subj
        r_final = 1.0 / (1.0 + np.exp(-posterior_logit))

        # 2. 反应性控制：对称反弹逻辑
        if prev_outcome == 'SS':
            # pos=1: 施加 SS 扰动并记忆
            self.current_rt_shift = self.rt_shift_ss
            self._last_stop_shift = self.rt_shift_ss
        elif prev_outcome == 'SE':
            # pos=1: 施加 SE 扰动并记忆
            self.current_rt_shift = self.rt_shift_se
            self._last_stop_shift = self.rt_shift_se
        elif self.run_length == 1:
            # pos=2: 距离上一个 Stop 恰好经过了 1 个 Go
            # 执行“同等 shift 回来” (翻转符号)
            self.current_rt_shift = -self._last_stop_shift
        else:
            # pos=3 及以后: 扰动彻底清零
            self.current_rt_shift = 0.0
            self._last_stop_shift = 0.0

        # 3. 更新 run_length 供下个 trial 判断位置
        if trial_type == 0:  
            self.run_length += 1
        else:           
            self.run_length = 0  

        return r_final, Er, h_subj