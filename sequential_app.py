import streamlit as st
import numpy as np
import plotly.graph_objects as go
import pandas as pd

# ==========================================
# 1. HDBM Model Definition
# ==========================================
class HDBM:
    """
    Hybrid Dynamic Belief Model (HDBM)
    Simplified version with additive_1 fusion and pre-fitted Discrete Weibull hazard.
    """
    def __init__(self, alpha_go=0.85, alpha_stop=0.85, rho=0.6, a0=5.0, b0=1.0):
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
        idx = min(run_length, len(self.hazard_values) - 1)
        return self.hazard_values[idx]

    def simu_task(self, sequence, return_details=False):
        a, b = self.a0, self.b0
        run_length = 0
        
        r_traj, Er_traj, h_traj, r_raw_traj = [], [], [], []

        for n, trial in enumerate(sequence):
            # 1. Pre-trial: Calculate expectations
            Er = b / (a + b)
            h = self._get_hazard(run_length)

            # 2. Fusion (Strictly additive_1)
            r_raw = (1.0 - self.rho) * Er + self.rho * h
            
            # 3. Safe clipping to prevent log(0) in downstream processing
            r_final = np.clip(r_raw, 1e-6, 1.0 - 1e-6)

            r_raw_traj.append(r_raw)
            r_traj.append(r_final)
            Er_traj.append(Er)
            h_traj.append(h)

            # 4. State Updates
            if trial == 0:  # Go trial
                a = (1.0 - self.alpha_go) * self.a0 + self.alpha_go * (a + 1.0)
                b = (1.0 - self.alpha_go) * self.b0 + self.alpha_go * b
                run_length += 1
            else:           # Stop trial
                a = (1.0 - self.alpha_stop) * self.a0 + self.alpha_stop * a
                b = (1.0 - self.alpha_stop) * self.b0 + self.alpha_stop * (b + 1.0)
                run_length = 0  

        if return_details:
            return np.array(r_traj), np.array(Er_traj), np.array(h_traj), np.array(r_raw_traj)
        return np.array(r_traj)

# ==========================================
# 2. Streamlit UI
# ==========================================
st.set_page_config(layout="wide", page_title="HDBM State Viewer")

st.title("Hybrid Dynamic Belief Model (HDBM) Visualization")
st.subheader("Sequence: 20 Go -> 1 Stop -> 4 Go -> 1 Stop -> 1 Go")

st.markdown("""
**Notice the difference in cognitive dynamics:**
* The **Blue Line (Bayesian $E[r]$)** is *Global*. It continuously updates and carries cognitive inertia across the session.
* The **Red Line (Hazard $h$)** is *Local*. It is driven by objective environmental statistics and perfectly resets to 0 after a Stop signal.
""")

# Sidebar Parameters
st.sidebar.header("Free Parameters")

st.sidebar.subheader("Belief Retention (Global)")
alpha_go = st.sidebar.slider("alpha_go (Go retention)", 0.0, 1.0, 0.85, 0.05)
alpha_stop = st.sidebar.slider("alpha_stop (Stop retention)", 0.0, 1.0, 0.85, 0.05)

st.sidebar.subheader("Hazard Weighting")
rho = st.sidebar.slider("rho (hazard weight)", 0.0, 1.0, 0.6, 0.05)

st.sidebar.markdown("---")
st.sidebar.markdown("**Fixed Parameters (Priors):**")
st.sidebar.markdown("`a0 = 5.0`")
st.sidebar.markdown("`b0 = 1.0`")
st.sidebar.markdown("*(Reflects objective base rate of 1/6)*")

# ==========================================
# Display Mathematical Formula
# ==========================================
st.write("---")
st.markdown("### Mathematical Formalization")

st.markdown("**1. Global Bayesian Expectation ($E[r]$)**")
st.latex(r"E[r]_t = \frac{b_t}{a_t + b_t}")

col_go, col_stop = st.columns(2)
with col_go:
    st.markdown("*Update on Go Trial:*")
    st.latex(r"a_{t+1} = (1 - \alpha_g)a_0 + \alpha_g(a_t + 1)")
    st.latex(r"b_{t+1} = (1 - \alpha_g)b_0 + \alpha_g b_t")
with col_stop:
    st.markdown("*Update on Stop Trial:*")
    st.latex(r"a_{t+1} = (1 - \alpha_s)a_0 + \alpha_s a_t")
    st.latex(r"b_{t+1} = (1 - \alpha_s)b_0 + \alpha_s(b_t + 1)")

st.markdown("**2. Local Weibull Hazard ($h(k)$)**")
st.markdown("*Calculated via fitted Discrete Weibull parameters ($q, \beta$)*")
st.latex(r"h(k) = 1 - q^{(k+1)^\beta - k^\beta}")

st.markdown(r"**3. Additive Fusion ($p(\text{stop})$)**")
st.latex(r"p(\text{stop})_t = (1 - \rho) \cdot E[r]_t + \rho \cdot h(k)")
st.write("---")

# ==========================================
# Simulation & Plotting
# ==========================================
# Task Sequence
sequence = [0] * 20 + [1] + [0] * 4 + [1] + [0]
trials_x = np.arange(1, len(sequence) + 1)

model = HDBM(alpha_go=alpha_go, alpha_stop=alpha_stop, rho=rho)
r_final, Er, h, r_raw = model.simu_task(sequence, return_details=True)

fig = go.Figure()

# E[r] Trace
fig.add_trace(go.Scatter(x=trials_x, y=Er, mode='lines+markers', 
                         name='E[r] (Bayesian Expectation)', 
                         line=dict(color='#3498db', width=2)))

# Hazard Trace
fig.add_trace(go.Scatter(x=trials_x, y=h, mode='lines+markers', 
                         name='h(k) (Hazard Function)', 
                         line=dict(color='#e74c3c', width=2)))

# Final p(stop) Trace
fig.add_trace(go.Scatter(x=trials_x, y=r_final, mode='lines+markers', 
                         name='p(stop) (Fused Belief)', 
                         line=dict(color='black', width=3)))

# Add Vertical lines for Stop trials
stop_indices = [i + 1 for i, trial in enumerate(sequence) if trial == 1]
for stop_idx in stop_indices:
    fig.add_vline(x=stop_idx, line_dash="dash", line_color="orange", 
                  annotation_text="Stop Signal", annotation_position="top right")

fig.update_layout(
    xaxis_title="Trial Number",
    yaxis_title="Probability",
    height=600,
    hovermode="x unified",
    title="HDBM Component Trajectories (Dynamic State Variables)"
)
fig.update_xaxes(tickmode='linear', tick0=1, dtick=1)
fig.update_yaxes(range=[0, 1])

st.plotly_chart(fig, use_container_width=True)

# Summary Table
st.write("**Summary Data at Key Trials:**")
summary_indices = [0, 19, 20, 24, 25]
summary_data = {
    "Trial": [i + 1 for i in summary_indices],
    "Event": ["First Go", "20th Go (Peak Hazard)", "1st Stop", "4th Go (Local Peak)", "2nd Stop"],
    "E[r] (Global)": [np.round(Er[i], 4) for i in summary_indices],
    "Hazard (Local)": [np.round(h[i], 4) for i in summary_indices],
    "p(stop)": [np.round(r_final[i], 4) for i in summary_indices]
}
st.table(pd.DataFrame(summary_data))

# streamlit run sequential_app.py

