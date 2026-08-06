import numpy as np

class HDBM:
    """
    Hybrid Dynamic Belief Model (HDBM) for the Stop Signal Task.
    
    Simplified version utilizing parametric Beta distribution updating with distinct
    retention rates for Go and Stop trials, and an additive fusion rule for the hazard function.
    """

    def __init__(self, alpha_go=0.85, alpha_stop=0.85, rho=0.6, a0=5.0, b0=1.0):
        """
        Initialize the HDBM model.
        
        Parameters:
            alpha_go (float): Memory retention rate after Go trials.
            alpha_stop (float): Memory retention rate after Stop trials.
            rho (float): Weight of the hazard function in the additive fusion.
            a0 (float): Initial prior parameter alpha (Go counts). Default 5.0 reflects 1/6 objective stop probability.
            b0 (float): Initial prior parameter beta (Stop counts). Default 1.0 reflects 1/6 objective stop probability.
        """
        self.alpha_go = alpha_go
        self.alpha_stop = alpha_stop
        self.rho = rho
        self.a0 = a0
        self.b0 = b0

        # Fitted Discrete Weibull Hazard values (20 trials max)
        self.hazard_values = np.array([
            0.07252758332373088, 0.14257722468970535, 0.1895734673061642, 
            0.227324974738488, 0.2594647269947937, 0.28769287782116837, 
            0.31298041466296533, 0.335947863891351, 0.3570220441051599, 
            0.3765122697214067, 0.3946516400170571, 0.4116212474807469,
            0.4275652539495114, 0.4426007386426758, 0.4568243856174501, 
            0.4703171735810452, 0.48314775536348675, 0.49537495043153557, 
            0.5070496205964743, 0.5182161066073958
        ])

    def _get_hazard(self, run_length):
        """Return hazard value for a given number of consecutive go trials."""
        idx = min(run_length, len(self.hazard_values) - 1)
        return self.hazard_values[idx]

    def simu_task(self, sequence, block_size=None, return_details=False):
        """
        Run the HDBM simulation over a trial sequence.

        Args:
            sequence (list or np.array): Sequence of trials (0 = go, 1 = stop).
            block_size (int, optional): Resets the run length counter at block boundaries.
            return_details (bool): If True, returns (r_traj, Er_traj, h_traj).

        Returns:
            np.array: Predicted probability of stop for each trial.
        """
        a, b = self.a0, self.b0
        run_length = 0
        
        r_traj = []
        Er_traj = []
        h_traj = []

        for n, trial in enumerate(sequence):
            # 1. Pre-trial: Calculate current subjective expectation
            Er = b / (a + b)
            h = self._get_hazard(run_length)

            # 2. Pre-trial: Fuse decision signals (additive_1 mechanism)
            r_raw = (1.0 - self.rho) * Er + self.rho * h

            # 3. Safe clipping to prevent log(0) in downstream likelihoods
            r_final = np.clip(r_raw, 1e-6, 1.0 - 1e-6)

            # Store trajectories
            r_traj.append(r_final)
            Er_traj.append(Er)
            h_traj.append(h)

            # 4. Post-trial: Physical stimulus appears, update internal parameters
            if trial == 0:  # Go Trial
                a = (1.0 - self.alpha_go) * self.a0 + self.alpha_go * (a + 1.0)
                b = (1.0 - self.alpha_go) * self.b0 + self.alpha_go * b
                run_length += 1
            else:           # Stop Trial
                a = (1.0 - self.alpha_stop) * self.a0 + self.alpha_stop * a
                b = (1.0 - self.alpha_stop) * self.b0 + self.alpha_stop * (b + 1.0)
                run_length = 0  

            # 5. Handle Block Resets
            if block_size is not None and (n + 1) % block_size == 0:
                run_length = 0
                a, b = self.a0, self.b0

        if return_details:
            return np.array(r_traj), np.array(Er_traj), np.array(h_traj)
        
        return np.array(r_traj)