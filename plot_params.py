import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 1. 定义文件路径
current_dir = os.getcwd()  
# file_name = 'params_posteriors_10p_v1.csv'  
# file_name = 'params_posteriors_8p_v5.csv'  
file_name = 'params_posteriors_7p_v4.csv'  



file_path = os.path.join(current_dir, file_name)

print(f"正在读取文件: {file_path}")

try:
    df = pd.read_csv(file_path)
except FileNotFoundError:
    print(f"找不到文件 {file_name}，请确保它和 Python 脚本在同一个文件夹下！")
    exit()

# ==========================================
# 更新功能：计算并打印各个参数群体 mean 值的 20%, 50%, 80% 分位数
# ==========================================
print("\n" + "="*60)
print("各个参数群体 mean 值的分布特征 (分位数)：")
print("="*60)

# 按照参数名分组，计算 mean 列的 0.2, 0.5, 0.8 分位数，并展开成表格形式
quantiles_df = df.groupby('index')['mean'].quantile([0.2, 0.5, 0.8]).unstack()

# 打印表头
print(f"{'Parameter':<18} | {'20% Quantile':<12} | {'50% (Median)':<12} | {'80% Quantile':<12}")
print("-" * 60)

# 遍历打印每个参数的具体数值，保留四位小数
for param in quantiles_df.index:
    q20 = quantiles_df.loc[param, 0.2]
    q50 = quantiles_df.loc[param, 0.5]
    q80 = quantiles_df.loc[param, 0.8]
    print(f"{param:<18} | {q20:<12.4f} | {q50:<12.4f} | {q80:<12.4f}")
print("="*60 + "\n")


# ==========================================
# 剔除不需要画图的参数 'rate_stop_trial'
# ==========================================
df_plot = df[df['index'] != 'rate_stop_trial']

# 2. 设置绘图风格
sns.set_theme(style="whitegrid", palette="muted")

# 3. 获取剩余需要画图的参数名称
parameters = df_plot['index'].unique()

# 4. 动态计算子图的排版 (每行 3 个子图)
n_cols = 3
n_rows = (len(parameters) + n_cols - 1) // n_cols

# 创建画布和子图阵列
fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
axes = axes.flatten()

# 5. 遍历每个参数并绘制子图
for i, param in enumerate(parameters):
    ax = axes[i]
    param_data = df_plot[df_plot['index'] == param]
    
    # 画图：判断数据量是否足够画平滑曲线
    if len(param_data) > 1:
        sns.histplot(data=param_data, x='mean', kde=True, ax=ax, color='cornflowerblue', bins=10)
    else:
        sns.histplot(data=param_data, x='mean', kde=False, ax=ax, color='cornflowerblue', bins=10)
        
    ax.set_title(f'Parameter: {param}', fontweight='bold', fontsize=12)
    ax.set_xlabel('Mean Estimate')
    ax.set_ylabel('Subject Count')

# 6. 隐藏多出来的空白子图
for j in range(len(parameters), len(axes)):
    axes[j].set_visible(False)

plt.tight_layout()

# 7. 保存图片，不显示
# save_name = 'parameter_distributions_10p.png'
# save_path = os.path.join(current_dir, save_name)

# plt.savefig(save_path, dpi=300, bbox_inches='tight')
# plt.close()

# print(f"图片已成功保存至: {save_path}")

# /Users/w/sst-hdbm-mac/params_posteriors_10p_v1.csv
# ============================================================
# 各个参数群体 mean 值的分布特征 (分位数)：
# ============================================================
# Parameter          | 20% Quantile | 50% (Median) | 80% Quantile
# ------------------------------------------------------------
# cost_go_error      | 3.3116       | 5.9620       | 12.1509     
# cost_go_missing    | 9.6712       | 12.3144      | 14.6324     
# cost_stop_error    | 3.2073       | 4.9424       | 7.9564      
# cost_time          | 0.0297       | 0.0425       | 0.0701      
# inv_temp           | 38.4637      | 44.1798      | 51.1014     
# q_d                | 0.6615       | 0.6977       | 0.7552      
# q_d_n              | 0.1379       | 0.2990       | 0.6053      
# q_s                | 0.8194       | 0.8640       | 0.9070      
# q_s_n              | 0.1450       | 0.1984       | 0.2861      
# rate_stop_trial    | 0.1667       | 0.1667       | 0.1667      
# tau                | 4.8550       | 5.9250       | 7.4404      
# ============================================================


# /Users/w/sst-hdbm-mac/params_posteriors_8p_v5.csv
# ============================================================
# 各个参数群体 mean 值的分布特征 (分位数)：
# ============================================================
# Parameter          | 20% Quantile | 50% (Median) | 80% Quantile
# ------------------------------------------------------------
# cost_go_error      | 3.4865       | 6.8447       | 16.1109     
# cost_go_missing    | 14.6324      | 14.6324      | 14.6324     
# cost_stop_error    | 3.8064       | 5.5621       | 8.3062      
# cost_time          | 0.0349       | 0.0486       | 0.0753      
# inv_temp           | 34.5001      | 42.4356      | 50.9589     
# q_d                | 0.6529       | 0.6839       | 0.7285      
# q_d_n              | 0.1061       | 0.2053       | 0.5131      
# q_s                | 0.8239       | 0.8826       | 0.9279      
# q_s_n              | 0.1984       | 0.1984       | 0.1984      
# rate_stop_trial    | 0.1667       | 0.1667       | 0.1667      
# tau                | 4.7458       | 5.6770       | 7.0914      
# ============================================================

# /Users/w/sst-hdbm-mac/params_posteriors_7p_v4.csv
# ============================================================
# 各个参数群体 mean 值的分布特征 (分位数)：
# ============================================================
# Parameter          | 20% Quantile | 50% (Median) | 80% Quantile
# ------------------------------------------------------------
# cost_go_error      | 3.1565       | 6.0563       | 13.2811     
# cost_go_missing    | 14.6324      | 14.6324      | 14.6324     
# cost_stop_error    | 2.6760       | 4.4876       | 7.5861      
# cost_time          | 0.0258       | 0.0404       | 0.0667      
# inv_temp           | 27.2026      | 38.9977      | 51.0993     
# q_d                | 0.6309       | 0.6574       | 0.6866      
# q_d_n              | 0.1061       | 0.1061       | 0.1061      
# q_s                | 0.8283       | 0.8973       | 0.9410      
# q_s_n              | 0.1984       | 0.1984       | 0.1984      
# rate_stop_trial    | 0.1667       | 0.1667       | 0.1667      
# tau                | 4.9058       | 6.0620       | 7.7110      
# ============================================================
