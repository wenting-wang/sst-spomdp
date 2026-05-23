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
save_name = 'parameter_distributions_10p.png'
save_path = os.path.join(current_dir, save_name)

plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"图片已成功保存至: {save_path}")


# ============================================================
# params_posteriors_10p_v1
# 各个参数群体 mean 值的分布特征 (分位数)：
# ============================================================
# Parameter          | 20% Quantile | 50% (Median) | 80% Quantile
# ------------------------------------------------------------
# cost_go_error      | 8.0630       | 12.7641      | 17.9127     
# cost_go_missing    | 1.9914       | 2.5144       | 3.5347      
# cost_stop_error    | 10.7314      | 15.4010      | 22.8246     
# cost_time          | 0.1226       | 0.1728       | 0.2259      
# inv_temp           | 50.4067      | 55.7647      | 59.9311     
# q_d                | 0.6399       | 0.6791       | 0.7451      
# q_d_n              | 0.1229       | 0.2199       | 0.3788      
# q_s                | 0.7137       | 0.7528       | 0.8126      
# q_s_n              | 0.1302       | 0.2221       | 0.3258      
# rate_stop_trial    | 0.1667       | 0.1667       | 0.1667      
# tau                | 6.5454       | 9.6790       | 13.9306     
# ============================================================

# ============================================================
# params_posteriors_8p_v5
# 各个参数群体 mean 值的分布特征 (分位数)：
# ============================================================
# Parameter          | 20% Quantile | 50% (Median) | 80% Quantile
# ------------------------------------------------------------
# cost_go_error      | 12.5192      | 16.9223      | 22.2685     
# cost_go_missing    | 1.8115       | 2.2451       | 2.8582      
# cost_stop_error    | 8.2991       | 12.0288      | 15.8202     
# cost_time          | 0.1515       | 0.1884       | 0.2234      
# inv_temp           | 59.9300      | 59.9300      | 59.9300     
# q_d                | 0.6440       | 0.6745       | 0.7279      
# q_d_n              | 0.1370       | 0.2106       | 0.3202      
# q_s                | 0.7452       | 0.7944       | 0.8553      
# q_s_n              | 0.2200       | 0.2200       | 0.2200      
# rate_stop_trial    | 0.1667       | 0.1667       | 0.1667      
# tau                | 7.7874       | 11.2300      | 14.8890     
# ============================================================

# ============================================================
# params_posteriors_7p_v4
# 各个参数群体 mean 值的分布特征 (分位数)：
# ============================================================
# Parameter          | 20% Quantile | 50% (Median) | 80% Quantile
# ------------------------------------------------------------
# cost_go_error      | 7.7807       | 13.0819      | 20.9311     
# cost_go_missing    | 1.4850       | 1.6810       | 2.2687      
# cost_stop_error    | 8.8622       | 15.5742      | 23.4131     
# cost_time          | 0.1430       | 0.2089       | 0.2643      
# inv_temp           | 59.9300      | 59.9300      | 59.9300     
# q_d                | 0.6628       | 0.7040       | 0.8692      
# q_d_n              | 0.1370       | 0.1370       | 0.1370      
# q_s                | 0.7645       | 0.8532       | 0.9132      
# q_s_n              | 0.2200       | 0.2200       | 0.2200      
# rate_stop_trial    | 0.1667       | 0.1667       | 0.1667      
# tau                | 8.9558       | 12.9190      | 16.0000     
# ============================================================