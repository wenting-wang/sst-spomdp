import sys
from pathlib import Path
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import traceback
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
OUTPUT_TEX = OUT_DIR / "tab_lm_params.tex"

PARAMS_OF_INTEREST = [
    'q_d', 'q_s', 'cost_stop_error', 'cost_go_error', 'cost_time', 'tau'
]

PARAM_DISPLAY_NAMES = {
    'q_d': r"$\chi$",
    'q_s': r"$\delta$",
    'cost_stop_error': r"$c_{\text{se}}$",
    'cost_time': r"$c_{\text{t}}$",
    'tau': r"$\tau$",
    'cost_go_error': r"$c_{\text{ge}}$"
}

PREDICTORS_FORMULA = {
    'ADHD': 'adhd',
    'Sex': "C(sex, Treatment('Female'))",
    'IQ': 'iq',
    'Medication': 'adhd_med_flag',
    'ADHD_x_Sex': r"adhd:C(sex, Treatment('Female'))",
    'ADHD_x_IQ': r"adhd:iq",
    'ADHD_x_Med': r"adhd:adhd_med_flag"
}

PREDICTORS_EXTRACT = {
    'ADHD': 'adhd',
    'Sex': "C(sex, Treatment('Female'))[T.Male]",
    'IQ': 'iq',
    'Medication': 'adhd_med_flag',
    'ADHD_x_Sex': "adhd:C(sex, Treatment('Female'))[T.Male]",
    'ADHD_x_IQ': "adhd:iq",
    'ADHD_x_Med': "adhd:adhd_med_flag"
}

# --- Core Functions ---
def load_and_prep_data(params_path, stats_path, params_to_keep):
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
    
    req_cols = ['adhd', 'sex', 'iq', 'adhd_med_flag'] + [p for p in params_to_keep if p in df_baseline.columns]
    avail_cols = [c for c in req_cols if c in df_baseline.columns]
    df_clean = df_baseline.dropna(subset=avail_cols).copy()
    
    continuous_vars = ['adhd', 'iq'] + [p for p in params_to_keep if p in df_clean.columns]
    for col in continuous_vars:
        if df_clean[col].std() > 0:
            df_clean[col] = (df_clean[col] - df_clean[col].mean()) / df_clean[col].std()
            
    return df_clean

def fit_all_effect_sizes(df, params):
    rows = []
    base_terms = list(PREDICTORS_FORMULA.values())
    full_rhs = " + ".join(base_terms)
    
    for target_param in params:
        if target_param not in df.columns: continue
        dsub = df.dropna(subset=[target_param]).copy()
        if dsub.empty: continue
        
        try:
            model_full = smf.ols(formula=f"{target_param} ~ {full_rhs}", data=dsub).fit()
            r2_full = model_full.rsquared
            
            row_data = {'param': target_param, 'param_label': PARAM_DISPLAY_NAMES.get(target_param, target_param)}
            
            for pred_name, formula_term in PREDICTORS_FORMULA.items():
                extract_term = PREDICTORS_EXTRACT[pred_name]
                
                if extract_term not in model_full.params.index and ':' in extract_term:
                    parts = extract_term.split(':')
                    alt_term = f"{parts[1]}:{parts[0]}"
                    if alt_term in model_full.params.index:
                        extract_term = alt_term
                
                if extract_term in model_full.params.index:
                    beta = model_full.params[extract_term]
                    se = model_full.bse[extract_term]
                    p_val = model_full.pvalues[extract_term]
                else:
                    beta, se, p_val = np.nan, np.nan, np.nan
                
                reduced_terms = [t for t in base_terms if t != formula_term]
                reduced_rhs = " + ".join(reduced_terms)
                model_reduced = smf.ols(formula=f"{target_param} ~ {reduced_rhs}", data=dsub).fit()
                
                r2_reduced = model_reduced.rsquared
                
                partial_r2 = max(0.0, (r2_full - r2_reduced) / (1 - r2_reduced))
                cohens_f2 = partial_r2 / max(1 - partial_r2, 1e-10)
                
                row_data[f'{pred_name}_beta'] = beta
                row_data[f'{pred_name}_se'] = se
                row_data[f'{pred_name}_p'] = p_val
                row_data[f'{pred_name}_pr2'] = partial_r2
                row_data[f'{pred_name}_f2'] = cohens_f2
                
            rows.append(row_data)
        except Exception as e:
            print(f"Error on {target_param}: {e}")
            
    return pd.DataFrame(rows)

def build_latex_table(df_res, n_subjects):
    
    # Helper function: format numbers and wrap extreme values in math mode for LaTeX
    def fmt_num(val):
        if pd.isna(val): return ""
        res = f"{val:.4f}"
        if res == "0.0000" or res == "-0.0000":
            return "$<0.0001$"
        return res

    # Helper function: format p-values with significance stars
    def p_fmt(p):
        if pd.isna(p): return ""
        
        if p < 0.0001:
            base = "$<0.0001$"
        else:
            base = f"{p:.4f}"
        
        if p < 0.001:
            return base + r"$^{***}$"
        elif p < 0.01:
            return base + r"$^{**}$"
        elif p < 0.05:
            return base + r"$^{*}$"
        else:
            return base


    lines = [
        r"\begingroup",
        r"    \renewcommand{\arraystretch}{1.0}",
        r"    \footnotesize",
        r"    \begin{longtable}{l r r r r r}",
        r"        \caption{\textbf{Parameter Regression Coefficients and Effect Sizes}}",
        r"        \label{tab:param_regression} \\",
        r"        \toprule",
        r"        \textbf{Parameters} & ",
        r"        \multicolumn{1}{c}{\textbf{$\beta$}} & ",
        r"        \multicolumn{1}{c}{\textbf{SE}} & ",
        r"        \multicolumn{1}{c}{\textbf{$p$-value}} & ",
        r"        \multicolumn{1}{c}{\textbf{Partial $R^2$}} & ",
        r"        \multicolumn{1}{c}{\textbf{$f^2$}} \\",
        r"        \midrule",
        r"        \endfirsthead",
        r"",
        r"        ",
        r"        \multicolumn{6}{c}{{\tablename\ \thetable{} -- continued from previous page}} \\",
        r"        \toprule",
        r"        \textbf{Parameters} & ",
        r"        \multicolumn{1}{c}{\textbf{$\beta$}} & ",
        r"        \multicolumn{1}{c}{\textbf{SE}} & ",
        r"        \multicolumn{1}{c}{\textbf{$p$-value}} & ",
        r"        \multicolumn{1}{c}{\textbf{Partial $R^2$}} & ",
        r"        \multicolumn{1}{c}{\textbf{$f^2$}} \\",
        r"        \midrule",
        r"        \endhead",      
        r"",
        r"        \midrule",
        r"        \multicolumn{6}{r}{{Continued on next page}} \\",
        r"        \endfoot",      
        r"",
        r"        \bottomrule",
        rf"        \multicolumn{{6}}{{l}}{{\footnotesize Note: $N={n_subjects:,}$. $^* p<.05$, $^{{**}} p<.01$, $^{{***}} p<.001$.}} \\",
        r"        \endlastfoot"   
    ]

    predictor_groups = [
        ('ADHD', 'ADHD'),
        ('Sex', 'Sex (Male)'),
        ('IQ', 'IQ'),
        ('Medication', 'Medication'),
        ('ADHD_x_Sex', r'ADHD $\times$ Sex'),
        ('ADHD_x_IQ', r'ADHD $\times$ IQ'),
        ('ADHD_x_Med', r'ADHD $\times$ Medication')
    ]

    for i, (pred_key, pred_label) in enumerate(predictor_groups):
        if i > 0:
            lines.append(r"        \midrule")
        
        # Category headers
        lines.append(rf"        \textbf{{{pred_label}}} & & & & & \\")
        
        for _, r in df_res.iterrows():
            param_name = r['param_label']
            b = r[f'{pred_key}_beta']
            se = r[f'{pred_key}_se']
            p = r[f'{pred_key}_p']
            pr2 = r[f'{pred_key}_pr2']
            f2 = r[f'{pred_key}_f2']
            
            if pd.isna(b): continue
            
            
            lines.append(
                rf"        \hspace{{4mm}} {param_name} & "
                rf"{fmt_num(b)} & {fmt_num(se)} & "
                rf"{p_fmt(p)} & {fmt_num(pr2)} & {fmt_num(f2)} \\"
            )
        
    lines.extend([
        r"    \end{longtable}",
        r"\endgroup"
    ])
    
    return "\n".join(lines)


# --- Main ---
def main():
    
    # Formatter exclusively for the console printout
    def fmt_print(val):
        if pd.isna(val): return "     NaN"
        s = f"{val:8.4f}"
        if s.strip() == "0.0000" or s.strip() == "-0.0000":
            return "<0.0001".rjust(8)
        return s

    try:
        df = load_and_prep_data(PARAMS_CSV, STATS_CSV, PARAMS_OF_INTEREST)
        n_sub = len(df)
        if df.empty: return
        
        res_df = fit_all_effect_sizes(df, PARAMS_OF_INTEREST)
        
        print("\n" + "="*85)
        print(f" ALL PREDICTORS & INTERACTIONS EFFECT SIZES (N = {n_sub})")
        print("="*85)
        
        predictors_to_print = ['ADHD', 'Sex', 'IQ', 'Medication', 'ADHD_x_Sex', 'ADHD_x_IQ', 'ADHD_x_Med']
        
        for pred in predictors_to_print:
            print(f"\n--- {pred.replace('_', ' ').upper()} ---")
            print(f"{'Param':<15} | {'Beta':>8} | {'SE':>8} | {'p-value':>8} | {'Part_R2':>8} | {'f2':>8}")
            print("-" * 70)
            for _, r in res_df.iterrows():
                print(f"{r['param']:<15} | {fmt_print(r[f'{pred}_beta'])} | {fmt_print(r[f'{pred}_se'])} | "
                      f"{fmt_print(r[f'{pred}_p'])} | {fmt_print(r[f'{pred}_pr2'])} | {fmt_print(r[f'{pred}_f2'])}")
        
        print("\n" + "="*85)
        
        with open(OUTPUT_TEX, "w") as f:
            f.write(build_latex_table(res_df, n_sub))
        print(f"\nSaved minimalist vertical LaTeX table to: {OUTPUT_TEX}")
        
    except Exception as e:
        print(f"Error: {e}")
        traceback.print_exc()

if __name__ == "__main__":
    main()