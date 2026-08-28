import streamlit as st
import numpy as np
import plotly.graph_objects as go

# ==========================================
# 0. Global Parameter Ranges
# ==========================================
PARAM_RANGES = {
    "alpha": (0.01, 0.99),
    "gamma": (0.1, 5.0),
    "w_err": (-10.0, 10.0)
}

# ==========================================
# 1. HDBM Model
# ==========================================
class HDBM:
    """
    HDBM integrating Beta-Bayesian global updating with a non-linearly 
    distorted objective Weibull hazard in Log-odds space.
    Incorporates w_err for differential impact of Stop Success (SS) vs Stop Error (SE).
    """
    def __init__(self, alpha=0.85, w_err=2.0, a0=0.833, b0=0.167, omega=5.0, gamma=2.0):
        self.alpha = alpha
        self.w_err = w_err  
        self.a0 = a0
        self.b0 = b0
        self.omega = omega
        self.gamma = gamma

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

    def simu_task(self, trials, outcomes, return_details=False):
        r_traj, Er_traj, h_subj_traj = [], [], []
        
        self.a = self.a0
        self.b = self.b0
        self.run_length = 0

        for i in range(len(trials)):
            trial_type = trials[i]
            prev_outcome = outcomes[i-1] if i > 0 else 'None'

            # Belief Update
            if prev_outcome in ['GS', 'GE', 'GM']:
                self.a = (1.0 - self.alpha) * self.a0 + self.alpha * (self.a + 1.0)
                self.b = (1.0 - self.alpha) * self.b0 + self.alpha * self.b
            elif prev_outcome == 'SS':
                self.a = (1.0 - self.alpha) * self.a0 + self.alpha * self.a
                self.b = (1.0 - self.alpha) * self.b0 + self.alpha * (self.b + 1.0)
            elif prev_outcome == 'SE':
                self.a = (1.0 - self.alpha) * self.a0 + self.alpha * self.a
                self.b = (1.0 - self.alpha) * self.b0 + self.alpha * np.maximum(0.0, self.b + self.w_err)            
            
            # Probability Fusion
            Er = self.b / (self.a + self.b)
            Er_clip = np.clip(Er, 1e-6, 1.0 - 1e-6)
            prior_logit = np.log(Er_clip / (1.0 - Er_clip))
            
            h_obj = self._get_hazard()
            h_subj = h_obj ** self.gamma
            
            posterior_logit = prior_logit + self.omega * h_subj
            r_final = 1.0 / (1.0 + np.exp(-posterior_logit))
            
            r_traj.append(r_final)
            Er_traj.append(Er)
            h_subj_traj.append(h_subj)

            if trial_type == 0:  
                self.run_length += 1
            else:           
                self.run_length = 0  

        if return_details:
            return np.array(r_traj), np.array(Er_traj), np.array(h_subj_traj)
        return np.array(r_traj)

# ==========================================
# 2. Streamlit UI
# ==========================================
st.set_page_config(layout="wide", page_title="HDBM Sequential App")

st.title("Sequential Learning under Risk and Uncertainty")
st.markdown("Bayesian + Hazard + Learn-from-error")

# Sidebar - HDBM Controls
st.sidebar.header("HDBM Configuration")

st.sidebar.markdown("**Shape Control:**")
gamma = st.sidebar.slider("gamma (Probability Distortion)", 
                          PARAM_RANGES["gamma"][0], PARAM_RANGES["gamma"][1], 3.0, 0.1)
omega = st.sidebar.slider("omega (Hazard Evidence Scale)", -5.0, 12.0, 5.0, 0.5)

st.sidebar.markdown("---")
st.sidebar.markdown("**Learning & Error Control:**")
alpha = st.sidebar.slider("alpha (Retention rate)", 
                          PARAM_RANGES["alpha"][0], PARAM_RANGES["alpha"][1], 0.85, 0.01)
w_err = st.sidebar.slider("w_err (Stop Error Penalty Weight)", 
                          PARAM_RANGES["w_err"][0], PARAM_RANGES["w_err"][1], 2.0, 0.1)

# Formulas 
st.write("---")
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("**1. Beta Parameters Update ($a, b$)**")
    st.latex(r"\text{If Go (GS/GE/GM): } a_t = (1-\alpha)a_0 + \alpha(a_{t-1} + 1), \ b_t = (1-\alpha)b_0 + \alpha b_{t-1}")
    st.latex(r"\text{If Stop Success (SS): } a_t = (1-\alpha)a_0 + \alpha a_{t-1}, \ b_t = (1-\alpha)b_0 + \alpha(b_{t-1} + 1)")
    st.latex(r"\text{If Stop Error (SE): } a_t = (1-\alpha)a_0 + \alpha a_{t-1}, \ b_t = (1-\alpha)b_0 + \alpha\max(0, b_{t-1} + w_{\text{err}})")
with col2:
    st.markdown("**2. Prior Expectation ($Er$) & Logit**")
    st.latex(r"E[r]_t = \frac{b_t}{a_t + b_t}")
    st.latex(r"\text{logit}(E[r]_t) = \ln\left(\frac{E[r]_t}{1 - E[r]_t}\right)")
with col3:
    st.markdown("**3. Hazard & Posterior Fusion**")
    st.latex(r"h_{subj}(n) = (h_{obj}(n))^\gamma")
    st.latex(r"\text{logit}(p_t) = \text{logit}(E[r]_t) + \omega \cdot h_{subj}(n)")

st.write("---")

# Simulation Sequence
sequence_trials = [0] * 20 + [1] + [0] * 4 + [1] + [0]
sequence_outcomes = ['GS'] * 20 + ['SS'] * 1 + ['GS'] * 4 + ['SE'] + ['GS'] 
trials_x = np.arange(1, len(sequence_trials) + 1)

model = HDBM(alpha=alpha, w_err=w_err, omega=omega, gamma=gamma)
r_final, Er, h_subj = model.simu_task(sequence_trials, sequence_outcomes, return_details=True)

fig = go.Figure()

fig.add_trace(go.Scatter(x=trials_x, y=Er, mode='lines+markers', 
                         name='E[r] (Bayesian Prior)', line=dict(color='#3498db', width=2)))
fig.add_trace(go.Scatter(x=trials_x, y=r_final, mode='lines+markers', 
                         name='p(stop) (Fused Posterior)', line=dict(color='black', width=3)))
fig.add_trace(go.Scatter(x=trials_x, y=h_subj * omega, mode='lines', 
                         name='Added Logit Evidence (ω * h_subj)', line=dict(color='#e74c3c', width=2, dash='dot'),
                         yaxis="y2"))

for idx, (trial, outcome) in enumerate(zip(sequence_trials, sequence_outcomes)):
    if trial == 1:
        color = "green" if outcome == 'SS' else "red"
        text = f"Stop ({outcome})"
        fig.add_vline(x=idx + 1, line_dash="dash", line_color=color, annotation_text=text)

fig.update_layout(
    xaxis_title="Trial Number", 
    yaxis=dict(title="Probability", range=[-0.05, 1.05]), 
    yaxis2=dict(title="Logit Evidence Scale", overlaying="y", side="right", showgrid=False),
    height=500, hovermode="x unified"
)
fig.update_xaxes(tickmode='linear', tick0=1, dtick=1)
st.plotly_chart(fig, use_container_width=True)