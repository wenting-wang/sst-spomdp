import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def analyze_empirical_se_accuracy(data_dir, clinical_csv_path):
    # ==========================================
    # 1. 加载允许的 subject_id 白名单
    # ==========================================
    try:
        clinical_df = pd.read_csv(clinical_csv_path)
        # 提取白名单，并做一个无脑清理：把所有前缀 NDAR_ 去掉，只保留核心的 INV... 部分
        valid_subjects = set(
            clinical_df['subject_id'].astype(str).apply(lambda x: x.replace('NDAR_', '').strip())
        )
        print(f"从 clinical_behavior.csv 中成功加载了 {len(valid_subjects)} 个有效被试 (Core IDs).")
    except Exception as e:
        print(f"读取 clinical_behavior.csv 失败: {e}")
        return

    # ==========================================
    # 2. 遍历数据目录并过滤被试
    # ==========================================
    zip_files = glob.glob(os.path.join(data_dir, '*.csv.zip'))
    print(f"🔍 找到 {len(zip_files)} 个压缩的数据文件。开始匹配并提取数据...")
    
    all_se_data = []
    processed_count = 0
    valid_file_count = 0
    
    for file in zip_files:
        try:
            # 提取核心 ID，兼容 NDAR_INVxxxx 和 INVxxxx
            basename = os.path.basename(file)
            
            # 找到包含 'INV' 的那一段作为 core ID
            parts = basename.split('_')
            core_id = None
            for p in parts:
                if 'INV' in p:
                    core_id = p
                    break
                    
            if not core_id or core_id not in valid_subjects:
                continue
                
            valid_file_count += 1
            
            # 如果在白名单里，读取需要的列
            df = pd.read_csv(file, usecols=['sst_expcon', 'sst_ssd_dur', 'sst_choiceacc', 'sst_inhibitacc'], low_memory=False)
            
            # 过滤条件：1. Stop Trial 且 2. 没憋住(Stop Error)
            se_df = df[(df['sst_expcon'] == 'VariableStopTrial') & (df['sst_inhibitacc'] == 0.0)].copy()
            
            if not se_df.empty:
                se_df = se_df.dropna(subset=['sst_ssd_dur', 'sst_choiceacc'])
                
                # 按照 50ms 自动分箱，处理由于屏幕刷新率带来的零头 (比如 48ms -> 50ms)
                se_df['ssd_bin'] = np.round(se_df['sst_ssd_dur'] / 50.0) * 50.0
                all_se_data.append(se_df[['ssd_bin', 'sst_choiceacc']])
                
            processed_count += 1
            if processed_count % 100 == 0:
                print(f"   已提取 {processed_count} 个匹配被试的数据...")
                
        except Exception as e:
            print(f"读取文件 {file} 时出错: {e}")
            continue

    if not all_se_data:
        print("❌ 没有找到任何有效的 Stop Error 数据！请检查路径或被试ID格式。")
        return

    # ==========================================
    # 3. 聚合数据并生成对比图
    # ==========================================
    print(f"\n🚀 数据提取完毕！共成功提取了 {valid_file_count} 个临床被试的数据。正在聚合分析...")
    merged_df = pd.concat(all_se_data, ignore_index=True)
    
    # 按照 SSD 计算平均准确率、标准误和试次数量
    summary = merged_df.groupby('ssd_bin')['sst_choiceacc'].agg(['mean', 'sem', 'count']).reset_index()
    
    # 过滤掉试次数量极少的极端 SSD 节点，防止画图飘飞
    summary = summary[summary['count'] >= 30]
    
    print("\n=== 临床被试子集：不同 SSD 下的 Stop Error 选择准确率 ===")
    print(summary.to_string(index=False))
    
    # 画图
    plt.figure(figsize=(8, 6))
    plt.rcParams['font.sans-serif'] = ['Arial']
    
    plt.errorbar(summary['ssd_bin'], summary['mean'], yerr=summary['sem'], 
                 fmt='-o', color='black', linewidth=2, capsize=4, label='Empirical Data (Clinical Subset)')
    
    plt.axhline(0.5, linestyle='--', color='gray', label='Chance Level (50%)')
    
    plt.title("Empirical Choice Accuracy on SE Trials (Clinical Subset)", fontweight='bold', fontsize=14)
    plt.xlabel("Stop Signal Delay (ms)", fontsize=12)
    plt.ylabel("Choice Accuracy Rate", fontsize=12)
    plt.ylim(0.45, 1.0)
    plt.xlim(-25, summary['ssd_bin'].max() + 25)
    
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.legend(loc='lower right', frameon=False)
    plt.tight_layout()
    
    output_name = 'Empirical_SE_Accuracy_Clinical.png'
    plt.savefig(output_name, dpi=300)
    print(f"\n🎉 图表已成功保存为 {output_name}")

# --- 运行代码 ---
if __name__ == "__main__":
    # 你指定的目录路径
    data_directory = '/Users/w/Desktop/data/sst_valid_base'
    clinical_csv = '/Users/w/sst-hdbm-mac/sst-pomdp-main/data/clinical_behavior.csv'
    
    analyze_empirical_se_accuracy(data_directory, clinical_csv)