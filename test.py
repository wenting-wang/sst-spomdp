import pandas as pd
df = pd.read_csv("/Users/w/sst-hdbm-mac/data/params_posteriors_hdbm_8p_v1.csv")
c_se_mean = df[df['index'] == 'cost_stop_error']['50%'].mean()
print(f"建议固定的 cost_stop_error 值为: {c_se_mean:.4f}")