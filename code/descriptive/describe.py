"""
Developers: Katie Keith 
Assistance from Claude Code

This script generates descriptive statistics table (Table 6 in the paper) 
"""
import pandas as pd
import numpy as np
import ast, re 
from statsmodels.stats.inter_rater import fleiss_kappa
from statsmodels.stats.inter_rater import aggregate_raters
import krippendorff

DATA_CSV = '../../data/opfed_v1.csv'
DATA_CSV_RAW = '../../data/opfed_raw_v1.csv'

task2valid = {
     1: ["yes", "no", "ambiguous"],
     2: ["yes", "no", "ambiguous"],
     3: ["utterance", "sentence", "-5 sentences", "-200+ tokens"],
     4: ["entailment", "contradiction", "neutral", "ambiguous"],
     5: ["utterance","sentence", "-5 sentences", "-200+ tokens"]
}

def basic_describe_table(df): 
    """
    Prints out table of descriptive stats (Table 10 in the paper)
    """

    aspect_cols = ['1_opinion', '2_mp', '3_mp_context', '4_stance_nli', '5_stance_nli_context']
    col2clean = {'1_opinion': 'Opinion', 
                 '2_mp': 'MP', 
                 '3_mp_context': 'MP Context', 
                 '4_stance_nli': 'StanceNLI', 
                 '5_stance_nli_context': 'StanceNLI Context'}

    print("\\begin{tabular}{lll}")
    print("\\toprule")
    print("Schema Aspect & Label & Count \\\\")
    print("\\midrule")

    for col_no, col in enumerate(aspect_cols):
        if col in df.columns:
            print(col)
            unique_vals = df[col].value_counts()
            
            for i, (val, count) in enumerate(unique_vals.items()):
                # Escape LaTeX special characters
                col_clean_name = col2clean[col]
                val_escaped = str(val).replace('_', '\\_').replace('&', '\\&').replace('%', '\\%').replace('#', '\\#')
                
                # Only show column name on first row for each column
                if i == 0:
                    print(f"{col_clean_name} & {val_escaped} & {count:,} \\\\")
                else:
                    print(f" & {val_escaped} & {count:,} \\\\")
        if col_no < len(aspect_cols)-1: 
            print("\\hline")

    print("\\bottomrule")
    print("\\end{tabular}")

def fleiss(df_raw): 
    """
    We apply Fleiss Kappa just to 1-opinion (no missing data)
    """
    out = df_raw['1_opinion'].to_numpy()
    arr = np.array([ast.literal_eval(s) for s in out])
    assert arr.shape == (1050, 3)
    table = aggregate_raters(arr)
    fleiss_score = fleiss_kappa(table[0], method='fleiss')
    print("1-Opinion, Fleiss Kappa: ", np.round(fleiss_score, 2)) 

def krippendorff_per_aspect(df, df_raw, aspect):
    # We report Krippendorff's Alpha for the subset that makes it to "final" (2/3 majority)
    final = df.dropna(subset=[aspect])
    subset = pd.merge(final, df_raw, on='unique_id', how='inner')
    subset = subset[['unique_id', aspect+'_x', aspect+'_y']]
    annotations = subset[aspect+'_y']
    
    # Extract task number from aspect name (e.g., "2_mp" -> 2)
    task_num = int(aspect.split('_')[0])
    valid_values = task2valid[task_num]
    
    # Create mapping from valid values to numeric codes
    value_to_code = {val: i for i, val in enumerate(valid_values)}
    
    arr = []
    for row in annotations:
        row = eval(row)
        new = []
        for element in row:
            if element in value_to_code:
                new.append(value_to_code[element])
            else: #nans or invalid values
                new.append(np.nan) 
        arr.append(new)
    arr = np.array(arr)
    data = arr.T # rows: annotators, columns: labels
    # "nominal" means "categorical" (not ordered categories)
    krip = krippendorff.alpha(reliability_data=data, level_of_measurement="nominal")
    print(aspect, ", Krip. Alpha=", np.round(krip, 2))

def inner_annotator_agreement(df, df_raw):
    """
    Fleiss or Krippendorff's Alpha for all aspects 
    """
    print("="*30+"\nInner-annotator agreement\n"+"="*30)
    fleiss(df_raw)

    # Test the generalized function with different aspects
    other_aspects = ["2_mp", "3_mp_context", "4_stance_nli", "5_stance_nli_context"]
    for aspect in other_aspects:
        if aspect in df.columns:
            krippendorff_per_aspect(df, df_raw, aspect)

if __name__ == "__main__":
    df = pd.read_csv(DATA_CSV)
    basic_describe_table(df)

    df_raw = pd.read_csv(DATA_CSV_RAW)
    inner_annotator_agreement(df, df_raw)