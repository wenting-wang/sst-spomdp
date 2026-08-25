import streamlit as st
import numpy as np
import plotly.graph_objects as go
import pandas as pd

# ==========================================
# 1. HDBM Model (Distorted Hazard + Log-odds)
# ==========================================

class HDBM:
    """
    HDBM integrating Beta-Bayesian global updating with a non-linearly 
    distorted objective Weibull hazard in Log-odds space.
    """
    def __init__(self, alpha_go=0.85, alpha_stop=0.85, a0=0.83, b0=0.17, omega=5.0, gamma=2.0):
    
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

# ==========================================
# 2. Streamlit UI
# ==========================================
st.set_page_config(layout="wide", page_title="Distorted Hazard HDBM")

st.title("Bayesian Log-Odds HDBM with Subjective Distortion")
st.markdown("Generates full-range probabilities and precise non-linear dynamics (e.g., U-shapes) using objective Weibull baselines.")

# Sidebar
st.sidebar.header("Model Configuration")
st.sidebar.markdown("**Shape Control:**")
gamma = st.sidebar.slider("gamma (Probability Distortion)", 0.1, 5.0, 3.0, 0.1)
omega = st.sidebar.slider("omega (Hazard Evidence Scale)", -5.0, 12.0, 5.0, 0.5)

st.sidebar.markdown("---")
st.sidebar.markdown("**Learning Control:**")
alpha_go = st.sidebar.slider("alpha_go (Go retention)", 0.0, 1.0, 0.85, 0.01)
alpha_stop = st.sidebar.slider("alpha_stop (Stop retention)", 0.0, 1.0, 0.85, 0.01)

st.sidebar.markdown("""
**How to get a U-Shape:**
* Set `gamma` > 2 (Flattens early hazard, spikes late hazard).
* Set `omega` > 10 (Amplifies the late spike to overcome the dropping prior).
""")

# Formulas 
st.write("---")
st.markdown("### Mathematical Formalization")
col1, col2 = st.columns(2)
with col1:
    st.markdown("**1. Global Prior (Logit)**")
    st.latex(r"\text{logit}(E[r]_t) = \ln\left(\frac{E[r]_t}{1 - E[r]_t}\right)")
    st.markdown("**2. Subjective Hazard Distortion**")
    st.latex(r"h_{subj}(n) = \left(h_{obj}(n)\right)^\gamma")
with col2:
    st.markdown("**3. Fusion in Log-odds Space**")
    st.latex(r"\text{logit}(p_t) = \text{logit}(E[r]_t) + \omega \cdot h_{subj}(n)")
    st.latex(r"p(\text{stop})_t = \frac{1}{1 + \exp(-\text{logit}(p_t))}")

st.markdown("**4. State Updates (Beta-Bayesian)**")
st.markdown(r"Initial Beta Prior: a_0 = {0.83}, b_0 = {0.17}")
col3, col4 = st.columns(2)
with col3:
    st.markdown("*Go Trial (trial = 0):*")
    st.latex(r"a_{t+1} = (1 - \alpha_{go}) a_0 + \alpha_{go} (a_t + 1)")
    st.latex(r"b_{t+1} = (1 - \alpha_{go}) b_0 + \alpha_{go} b_t")
with col4:
    st.markdown("*Stop Trial (trial = 1):*")
    st.latex(r"a_{t+1} = (1 - \alpha_{stop}) a_0 + \alpha_{stop} a_t")
    st.latex(r"b_{t+1} = (1 - \alpha_{stop}) b_0 + \alpha_{stop} (b_t + 1)")
st.write("---")

# Simulation
sequence = [0] * 20 + [1] + [0] * 4 + [1] + [0]
trials_x = np.arange(1, len(sequence) + 1)

model = HDBM(alpha_go=alpha_go, alpha_stop=alpha_stop, omega=omega, gamma=gamma)
r_final, Er, h_subj = model.simu_task(sequence, return_details=True)

fig = go.Figure()

# E[r] Trace
fig.add_trace(go.Scatter(x=trials_x, y=Er, mode='lines+markers', 
                         name='E[r] (Bayesian Prior)', line=dict(color='#3498db', width=2)))
# Final p(stop) Trace
fig.add_trace(go.Scatter(x=trials_x, y=r_final, mode='lines+markers', 
                         name='p(stop) (Fused Posterior)', line=dict(color='black', width=3)))

# Secondary axis for the distorted evidence
fig.add_trace(go.Scatter(x=trials_x, y=h_subj * omega, mode='lines', 
                         name='Added Logit Evidence (ω * h_subj)', line=dict(color='#e74c3c', width=2, dash='dot'),
                         yaxis="y2"))

for stop_idx in [i + 1 for i, trial in enumerate(sequence) if trial == 1]:
    fig.add_vline(x=stop_idx, line_dash="dash", line_color="orange", annotation_text="Stop Signal")

fig.update_layout(
    xaxis_title="Trial Number", 
    yaxis=dict(title="Probability", range=[-0.05, 1.05]), 
    yaxis2=dict(title="Logit Evidence Scale", overlaying="y", side="right", showgrid=False),
    height=500, hovermode="x unified"
)
fig.update_xaxes(tickmode='linear', tick0=1, dtick=1)
st.plotly_chart(fig, use_container_width=True)

# streamlit run sequential_app.py