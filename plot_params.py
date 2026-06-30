import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 1. 定义文件路径
current_dir = os.getcwd()  
# file_name = 'params_posteriors_10p_v1.csv'  
# file_name = 'params_posteriors_8p_v2.csv'  
# file_name = 'params_posteriors_7p_v3.csv'  
file_name = 'params_posteriors_6p_v1.csv'  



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
# cost_go_error      | 2.9139       | 4.9990       | 9.5809      
# cost_go_missing    | 11.9567      | 13.6887      | 15.9965     
# cost_stop_error    | 3.5046       | 5.2706       | 7.9236      
# cost_time          | 0.0291       | 0.0419       | 0.0671      
# inv_temp           | 37.9558      | 44.6534      | 51.8192     
# q_d                | 0.6510       | 0.6835       | 0.7286      
# q_d_n              | 0.1107       | 0.2214       | 0.4923      
# q_s                | 0.7613       | 0.8138       | 0.8701      
# q_s_n              | 0.0787       | 0.1348       | 0.2441      
# rate_stop_trial    | 0.1667       | 0.1667       | 0.1667      
# tau                | 4.4930       | 5.6640       | 7.4664      
# ============================================================

# /Users/w/sst-hdbm-mac/params_posteriors_8p_v2.csv
# ============================================================
# 各个参数群体 mean 值的分布特征 (分位数)：
# ============================================================
# Parameter          | 20% Quantile | 50% (Median) | 80% Quantile
# ------------------------------------------------------------
# cost_go_error      | 2.9042       | 5.7701       | 11.7328     
# cost_go_missing    | 9.5955       | 13.1139      | 15.7821     
# cost_stop_error    | 3.9926       | 5.9219       | 9.2870      
# cost_time          | 0.0334       | 0.0490       | 0.0868      
# inv_temp           | 44.6534      | 44.6534      | 44.6534     
# q_d                | 0.6473       | 0.6803       | 0.7328      
# q_d_n              | 0.1026       | 0.2361       | 0.5328      
# q_s                | 0.7835       | 0.8430       | 0.8984      
# q_s_n              | 0.0787       | 0.0787       | 0.0787      
# rate_stop_trial    | 0.1667       | 0.1667       | 0.1667      
# tau                | 4.3518       | 5.1500       | 6.5586      
# ============================================================


# /Users/w/sst-hdbm-mac/params_posteriors_7p_v3.csv
# ============================================================
# 各个参数群体 mean 值的分布特征 (分位数)：
# ============================================================
# Parameter          | 20% Quantile | 50% (Median) | 80% Quantile
# ------------------------------------------------------------
# cost_go_error      | 3.0803       | 6.9979       | 14.2897     
# cost_go_missing    | 15.7821      | 15.7821      | 15.7821     
# cost_stop_error    | 3.4134       | 4.9716       | 7.6315      
# cost_time          | 0.0316       | 0.0471       | 0.0809      
# inv_temp           | 44.6534      | 44.6534      | 44.6534     
# q_d                | 0.6409       | 0.6710       | 0.7161      
# q_d_n              | 0.0798       | 0.1671       | 0.4295      
# q_s                | 0.7598       | 0.8046       | 0.8610      
# q_s_n              | 0.0787       | 0.0787       | 0.0787      
# rate_stop_trial    | 0.1667       | 0.1667       | 0.1667      
# tau                | 4.7220       | 5.7120       | 7.3010      
# ============================================================