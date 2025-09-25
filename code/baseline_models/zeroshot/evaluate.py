"""
Once models are saved, this script evaluates the models 
"""

from pprint import pprint
import json, argparse, os 
import pandas as pd 
import numpy as np 
from sklearn.metrics import f1_score, accuracy_score
from collections import Counter
import xml.etree.ElementTree as ET

MODEL_OUTPUT_FILE = "outputs_2025-09-03.json"
MODELS = ['gpt-5','gpt-5-nano', "claude-4-1", "deepseek-chat"]
TASKS = ['1_opinion', '2_mp', '3_mp_context', '4_stance_nli', '5_stance_nli_context']

# Load task2model2outputfile from JSON file
task2model2outputfile = {}
with open(MODEL_OUTPUT_FILE, 'r') as f:
    task2model2outputfile = json.load(f)

DATA_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))), "data", "opfed_v1.csv")
print("DATA_CSV: ", DATA_CSV)

# When we convert the context tasks to binary tasks 
CONTEXT_TASKS_REPLACE = {"sentence": "yes", "utterance": "no", "-5 sentences": "no", "-200+ tokens": "no"}

task2valid = { #valid labels for the task 
    1: ["yes", "no"],
    2: ["yes", "no"],
    3: ["yes", "no"],
    4: ["entailment", "contradiction", "neutral"],
    5: ["yes", "no"]
}

# task2valid = { #valid labels for the task 
#     1: ["yes", "no", "ambiguous"],
#     2: ["yes", "no", "ambiguous"],
#     3: ["yes", "no"],
#     4: ["entailment", "contradiction", "neutral", "ambiguous"],
#     5: ["yes", "no"]
# }

# For Claude, map outputs into the same yes/no schema as task2valid
# Claude can make mistakes and output "None" => choose majority class 
claude_task2swaps = {
    1:{"Opinion":"yes", "No opinion":"no"},
    2:{"Monetary Policy": "yes", "Not Monetary Policy": "no"},
    3: {"More context": "yes", "Context sufficient": "no"},
    4: {"Entail":"entailment", "Contradict":"contradiction", "Neutral":"neutral"},
    5: {"More context": "yes", "Context sufficient": "no"}
}

# # For Claude, map outputs into the same yes/no schema as task2valid
# # Claude can make mistakes and output "None" => choose majority class 
# claude_task2swaps = {
#     1:{"Opinion":"yes", "No opinion":"no", "None":"yes"},
#     2:{"Monetary Policy": "yes", "Not Monetary Policy": "no", "None":"yes"},
#     3: {"More context": "yes", "Context sufficient": "no", "None":"yes"},
#     4: {"Entail":"entailment", "Contradict":"contradiction", "Neutral":"neutral", "None":"entailment"},
#     5: {"More context": "yes", "Context sufficient": "no", "None":"yes"}
# }

def parse_claude_xml(the_dict, model_name="claude-4-1"):
    """
    For Claude, these look something like this: 

    Input: 

    {"unique_id": "19811222_189_9", 
    "sent": "\"I might comment that Japan in particular seems to be a serious problem.\"", 
    "claude-4-1": "<response>\n<category>Not Monetary Policy</category>\n
        <explanation>This sentence is part of a discussion about international economic conditions, 
        specifically focusing on Japan's economic growth prospects and domestic demand issues. 
        While this is being discussed at what appears to be a Federal Reserve meeting, 
        the sentence itself is describing Japan's economic situation rather than discussing any U.S. Federal Reserve monetary policy actions such as interest rates, money supply, or discount rates. 
        The speaker is providing context about global economic conditions, which may inform monetary policy decisions but is not itself about monetary policy.</explanation>\n
        <confidence_score>0.85</confidence_score>\n</response>"}

    Output of this function: 
    "Not Monetary Policy"
    """ 
    xml_text = the_dict[model_name]
    if xml_text == None: return str(None) 
    try: 
        root = ET.fromstring(xml_text)
        category = root.find("category")
        if category is not None: 
            return category.text.strip()
        else:
            return str(None)
    except Exception as e: 
        print(the_dict["unique_id"], e)
        return str(None)

def gather_predictions(model_name, task_no, full_print=True): 
    fname = task2model2outputfile[f"task{task_no}"][model_name]
   #fname = f"./task{task_no}/{model_name}.jsonl"
    preds = []
    invalid_no = 0 
    with open(fname, 'r') as f: 
        for line in f: 
            dd = json.loads(line.strip())
            # if dd == "": continue # skip new lines

            if dd[model_name] == None: 
                pred = str(None)

            # Need something different for claude XML 
            elif model_name == "claude-4-1":
                pred_original = parse_claude_xml(dd)
                
                # If the prediction is None, randomly choose from valid options
                if pred_original == "None" or pred_original is None or (isinstance(pred_original, float) and pd.isna(pred_original)):
                    pred_original = str(np.random.choice(list(claude_task2swaps[task_no].keys())))
                
                # Switch to same format as other models 
                pred = claude_task2swaps[task_no].get(pred_original)
            else: 
                pred = json.loads(dd[model_name])['label']
            
            # Check if it's a valid label (compliance)
            if pred not in task2valid[task_no]: 
                invalid_no += 1
            preds.append({'y_pred': pred, 'unique_id': dd['unique_id']})
    if full_print: print(f"Num preds={len(preds)}, Num invalid labels={invalid_no}")
    return pd.DataFrame(preds)

def score(df, y_pred_df, colmn_name, full_print=True):
    # Inner join on id to make sure they're in the correct order  
    result = pd.merge(df, y_pred_df, on="unique_id", how="inner")
    y_true = result[colmn_name].to_list()
    y_pred = result['y_pred'].to_list()
    assert len(y_true) == len(y_pred)
    if full_print: print("len y_true=", len(y_true))
    acc = accuracy_score(y_true, y_pred)
    if colmn_name == "4_stance_nli":
        f1 = f1_score(y_true, y_pred, average='weighted')
    else:
        f1 = f1_score(y_true, y_pred, average='micro')
    if full_print: print(f"Acc={acc:0.2f}, F1={f1:0.2f}")
    return np.round(acc, 2), np.round(f1,2)

def run(print_f1=False, full_print=True): 
    # TODO: replace with full data path 
    df = pd.read_csv(DATA_CSV)

    # printouts
    acc_latex = """"""
    f1_latex=""""""
    
    # Go thru tasks one at time 
    for model in MODELS:
        print(model)
        model_acc = ""
        model_f1 = "" 
        for task_no in range(5):
            colmn_name = TASKS[task_no]
            if full_print: print(task_no, colmn_name)
            df_subset = df[df[colmn_name].notna()]

            # TODO: drop the ambious options for 1, 2, 4 
            if task_no+1 in [1, 2, 4]:
                df_subset = df_subset[df_subset[colmn_name].isin(task2valid[int(task_no)+1])]
                if full_print: print("Num after removing ambiguous=", len(df_subset))

            # For tasks 3 and 5, need to collapse "sentence"=> yes, all else => no 
            if task_no+1 in [3, 5]:
                df_subset = df_subset.rename(columns={colmn_name: colmn_name+"_OLD"})
                df_subset[colmn_name] = df_subset[colmn_name+"_OLD"].replace(CONTEXT_TASKS_REPLACE)
                df_subset = df_subset[df_subset[colmn_name].isin(["yes", "no"])] #remove (the very few) ambiguous
            
            y_true = df_subset[colmn_name].to_numpy()
            if full_print: print("Y_true dist:", Counter(y_true))

            y_pred_df = gather_predictions(model, task_no+1, full_print=full_print)
            if full_print: print("Y_pred dist:", Counter(y_pred_df['y_pred'].to_list()))
            acc, f1 = score(df_subset, y_pred_df, colmn_name, full_print=full_print)
            model_acc += str(acc) +"&"
            model_f1 += str(f1) + "&"
            if full_print: 
                print("===="*10)
        if not print_f1:
            print("Accuracy for latex: ") 
            print(model_acc.strip("&"))
        elif print_f1:
            print("(Binary) F1 for latex: ") 
            print(model_f1.strip("&"))
        print("***"*20)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--f1", help="if true, prints out weighted f1 for latex", action='store_true')
    parser.add_argument("--full_print", help="if true, prints out all info", action='store_true')
    args = parser.parse_args()
    run(print_f1=args.f1, full_print=args.full_print)