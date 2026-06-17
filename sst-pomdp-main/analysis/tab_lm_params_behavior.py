import sys
from pathlib import Path
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
import warnings

warnings.filterwarnings("ignore")

# --- Configuration & Paths ---
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
OUT_DIR = PROJECT_ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PARAMS_CSV = DATA_DIR / "params_posteriors_6p_v3.csv" 
STATS_CSV = DATA_DIR / "clinical_behavior.csv"
OUTPUT_COMP_TEX = OUT_DIR / "tab_lm_params_behavior.tex"

# --- Feature Sets ---
CLASSIC_METRICS = ['ssrt', 'mrt_gs', 'std_go_rt'] 
POMDP_PARAMS = ['q_d', 'q_s', 'cost_stop_error', 'cost_go_error', 'cost_time', 'tau']
COVARIATES = ["C(sex, Treatment('Female'))", "iq", "adhd_med_flag"]

# --- Core Functions ---
def load_and_prep_data(params_path, stats_path, params_to_keep, classic_to_keep):
    try:
        df_param = pd.read_csv(params_path)
        df_stats = pd.read_csv(stats_path)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"Missing file: {e.filename}")

    if 'subject_year' in df_param.columns:
        df_param = df_param.rename(columns={"subject_year": "year"})
    
    df_param['year'] = df_param['year'].astype(str)
    df_pivot = df_param.pivot_table(index=['subject_id', 'year'], columns='index', values='mean').reset_index()
    df_pivot.columns.name = None
    
    df_stats['year'] = df_stats['year'].astype(str)
    df_pivot['subject_id'] = df_pivot['subject_id'].str.replace('NDAR_', '', regex=False)
    
    df_merged = pd.merge(df_stats, df_pivot, on=['subject_id', 'year'], how='inner')
    df_baseline = df_merged[df_merged['year'] == 'baseline'].copy()
    
    req_cols = ['adhd', 'sex', 'iq', 'adhd_med_flag'] + params_to_keep + classic_to_keep
    avail_cols = [c for c in req_cols if c in df_baseline.columns]
    
    df_clean = df_baseline.dropna(subset=avail_cols).copy()
    
    continuous_vars = ['adhd', 'iq'] + params_to_keep + classic_to_keep
    for col in continuous_vars:
        if col in df_clean.columns and df_clean[col].std() > 0:
            df_clean[col] = (df_clean[col] - df_clean[col].mean()) / df_clean[col].std()
            
    return df_clean

def build_comparison_latex(results_list, n_subjects):
    lines = [
        r"\begingroup",
        r"    \renewcommand{\arraystretch}{1.2}",
        r"    \footnotesize",
        r"    \begin{table}[H]",
        r"        \centering",
        r"        \caption{\textbf{Regression Predictor Set Comparison}}",
        r"        \label{tab:predictor_comparison}",
        r"        \vspace{2mm}",
        r"        \begin{tabular}{l l r r c c}",
        r"        \toprule",
        r"        \textbf{Predictor Set} & \textbf{Included Variables} & \textbf{Adjusted $R^2$} & \textbf{BIC} & \textbf{$\Delta$ BIC} & \textbf{LRT $p$-value} \\",
        r"        \midrule"
    ]

    for res in results_list:
        model_name = res['name']
        predictors = res['predictors']
        r2 = f"{res['adj_r2']:.4f}"
        bic = f"{res['bic']:.1f}"
        
        delta_bic = f"{res['delta_bic']:.1f}"
        if res['delta_bic'] == 0:
            delta_bic = r"\textbf{0.0}"
            
        p_val = res['lrt_p']
        if p_val == "---":
            p_str = p_val
        elif float(p_val) < 0.001:
            p_str = "$<0.001$"
        else:
            p_str = f"{float(p_val):.3f}"
            
        lines.append(rf"        {model_name} & {predictors} & {r2} & {bic} & {delta_bic} & {p_str} \\")

    lines.extend([
        r"        \bottomrule",
        rf"        \multicolumn{{6}}{{p{{0.95\linewidth}}}}{{\footnotesize Note: $N={n_subjects:,}$. All regressions include Sex, IQ, and Medication status as baseline covariates. The Likelihood Ratio Test (LRT) compares the Combination against the Classic metrics to test for significant incremental variance explained by the POMDP parameters. $\Delta$ BIC is calculated relative to the lowest BIC value.}}"
        r"        \end{tabular}",
        r"    \end{table}",
        r"\endgroup"
    ])
    return "\n".join(lines)


def main():
    try:
        df = load_and_prep_data(PARAMS_CSV, STATS_CSV, POMDP_PARAMS, CLASSIC_METRICS)
        n_sub = len(df)
        if df.empty: return
        
        covariates_str = " + ".join(COVARIATES)
        classic_str = " + ".join(CLASSIC_METRICS)
        pomdp_str = " + ".join(POMDP_PARAMS)
        
        form_classic = f"adhd ~ {classic_str} + {covariates_str}"
        form_pomdp = f"adhd ~ {pomdp_str} + {covariates_str}"
        form_combined = f"adhd ~ {classic_str} + {pomdp_str} + {covariates_str}"
        
        fit_classic = smf.ols(formula=form_classic, data=df).fit()
        fit_pomdp = smf.ols(formula=form_pomdp, data=df).fit()
        fit_combined = smf.ols(formula=form_combined, data=df).fit()
        
        anova_results = anova_lm(fit_classic, fit_combined)
        lrt_p = anova_results['Pr(>F)'].iloc[1]
        
        models = [
            {'name': 'Classic metrics', 'fit': fit_classic, 'predictors': 'SSRT, Mean Go RT, Go RT SD'},
            {'name': 'POMDP Model', 'fit': fit_pomdp, 'predictors': 'POMDP Parameters'},
            {'name': 'Combination', 'fit': fit_combined, 'predictors': 'Classic metrics + POMDP Parameters'}
        ]
        
        min_bic = min([m['fit'].bic for m in models])
        
        results_out = []
        print("\n" + "="*85)
        print(" REGRESSION PREDICTOR SET COMPARISON")
        print("="*85)
        print(f"{'Predictor Set':<18} | {'Adjusted R2':>11} | {'BIC':>8} | {'Delta BIC':>9} | {'LRT p-value':>11}")
        print("-" * 85)
        
        for m in models:
            adj_r2 = m['fit'].rsquared_adj
            bic = m['fit'].bic
            dbic = bic - min_bic
            
            pval_disp = lrt_p if m['name'] == 'Combination' else "---"
            pval_print = f"{lrt_p:.4e}" if m['name'] == 'Combination' else "---"
            
            results_out.append({
                'name': m['name'],
                'predictors': m['predictors'],
                'adj_r2': adj_r2,
                'bic': bic,
                'delta_bic': dbic,
                'lrt_p': pval_disp
            })
            
            model_str = f"*{m['name']}*" if dbic == 0 else m['name']
            print(f"{model_str:<18} | {adj_r2:11.4f} | {bic:8.1f} | {dbic:9.1f} | {pval_print:>11}")
            
        print("="*85)
        
        tex_output = build_comparison_latex(results_out, n_sub)
        with open(OUTPUT_COMP_TEX, "w") as f:
            f.write(tex_output)
            
        print(f"\nSaved Predictor Set Comparison Table to: {OUTPUT_COMP_TEX}")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()