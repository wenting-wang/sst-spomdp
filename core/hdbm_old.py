import numpy as np

# ==========================================
# 1. HDBM Model (Distorted Hazard + Log-odds)
# ==========================================

class HDBM:
    """
    HDBM integrating Beta-Bayesian global updating with a non-linearly 
    distorted objective Weibull hazard in Log-odds space.
    """
    # def __init__(self, alpha_go=0.85, alpha_stop=0.85, a0=5.0, b0=1.0, omega=5.0, gamma=2.0):
    def __init__(self, alpha_go=0.85, alpha_stop=0.85, a0=0.833, b0=0.167, omega=5.0, gamma=2.0):
        self.alpha_go = alpha_go
        self.alpha_stop = alpha_stop
        self.a0 = a0
        self.b0 = b0
        self.omega = omega
        self.gamma = gamma

        # Fitted Discrete Weibull Hazard values (20 trials max)
        self.hazard_values = np.array([
            0.07252758, 0.14257722, 0.18957347, 0.22732497, 0.25946473, 
            0.28769288, 0.31298041, 0.33594786, 0.35702204, 0.37651227, 
            0.39465164, 0.41162125, 0.42756525, 0.44260074, 0.45682439, 
            0.47031717, 0.48314776, 0.49537495, 0.50704962, 0.51821611
        ])

    def _get_hazard(self, run_length):
        idx = min(run_length, len(self.hazard_values) - 1)
        return self.hazard_values[idx]

    def simu_task(self, sequence, return_details=False):
        a, b = self.a0, self.b0
        run_length = 0
        
        r_traj, Er_traj, h_subj_traj = [], [], []

        for n, trial in enumerate(sequence):
            # 1. Global Baseline Calculation
            Er = b / (a + b)
            Er_clip = np.clip(Er, 1e-6, 1.0 - 1e-6)
            prior_logit = np.log(Er_clip / (1.0 - Er_clip))
            
            # 2. Local Hazard Subjective Distortion
            h_obj = self._get_hazard(run_length)
            # Apply subjective probability weighting
            h_subj = h_obj ** self.gamma
            
            # 3. Log-odds Fusion (Treating h_subj as evidence accumulation)
            posterior_logit = prior_logit + self.omega * h_subj
            
            # 4. Map back to probability space
            r_final = 1.0 / (1.0 + np.exp(-posterior_logit))
            
            r_traj.append(r_final)
            Er_traj.append(Er)
            h_subj_traj.append(h_subj)

            # 5. State Updates
            if trial == 0:  
                a = (1.0 - self.alpha_go) * self.a0 + self.alpha_go * (a + 1.0)
                b = (1.0 - self.alpha_go) * self.b0 + self.alpha_go * b
                run_length += 1
            else:           
                a = (1.0 - self.alpha_stop) * self.a0 + self.alpha_stop * a
                b = (1.0 - self.alpha_stop) * self.b0 + self.alpha_stop * (b + 1.0)
                run_length = 0  

        if return_details:
            return np.array(r_traj), np.array(Er_traj), np.array(h_subj_traj)
        return np.array(r_traj)