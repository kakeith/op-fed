"""
Deep Seek 

Can't use the nice response format schema of Open AI. But I can specify that 
I want a json output 
"""
from openai import OpenAI
import pandas as pd
import os, json, sys, argparse
from datetime import datetime
import time  
from tqdm import tqdm
from enum import Enum
from typing import Optional

MODEL = "deepseek-chat"
SLEEP_SECS = 0.1  # basic rate-limit
DATA_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))), "data", "opfed_v1.csv")
# Should look something like kkeith/op-fed/data/opfed_v1.csv
print("DATA_CSV: ", DATA_CSV)

has_ambig = False
is_dev = False

OUTPUT_FORMAT = """
Output in the following JSON format: 
"label": your label here, 
"explanation":  Give a short explanation.
"confidence": Include a numerical confidence score between 0 and 1
"""

def create_result_obj(uid: str, sent: str, response: str = None, error: Exception = None) -> dict:
    """Create a standardized result object for API responses."""
    return {
        "unique_id": uid,
        "sent": sent,
        MODEL: response if response else None,
        "error_message": str(error) if error else None
    }

def execute_api_call(client, prompt: str, uid: str, sent: str) -> tuple[dict, bool]:
    """Execute API call with standardized error handling."""
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            response_format={'type': 'json_object'}
        )
        return create_result_obj(uid, sent, resp.choices[0].message.content), True
    except Exception as e:
        return create_result_obj(uid, sent, error=e), False

def run_generic_task(client, df: pd.DataFrame, task_name: str, prompt_func, debug: bool = False):
    """Generic task runner to eliminate duplication across task functions."""
    folder = f"{task_name}/"
    os.makedirs(folder, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M")
    fname = folder + f"{MODEL}_{timestamp}.jsonl"
    
    good = bad = 0
    
    with open(fname, "w") as f:
        for _, row in tqdm(df.iterrows(), total=len(df)):
            row = row.to_dict()
            uid = row.get("unique_id")
            sent = row.get("sentence")
            
            prompt = prompt_func(row)
            obj, success = execute_api_call(client, prompt, uid, sent)
            
            if success:
                good += 1
            else:
                bad += 1
            
            if debug:
                print(obj)
                break
            
            f.write(json.dumps(obj) + "\n")
            time.sleep(SLEEP_SECS)
    
    print(f"Wrote to -> {fname}")
    print(f"Good output count={good}, Bad output count={bad}\n")

def run_task1(client, df): 
    def make_prompt_1_opinion(row): 
        sentence = row.get("sentence")

        if has_ambig:
            label_constraints = ["yes", "no", "ambiguous"]
        else:
            label_constraints = ["yes", "no"]

        prompt = f"""
            Is the author expressing an opinion in the sentence below? 
            Here, opinion is defined as the expression of a subjective perspective, recommendation, or position.

            Label constraints: {label_constraints}

            {OUTPUT_FORMAT}

            Sentence: {sentence}

            JSON ouput:
            """
        if is_dev:
            print("Prompt: ", prompt)
        return prompt
    
    run_generic_task(client, df, "task1", make_prompt_1_opinion)

def run_task2(client, df): 
    """
    Task 2: MP 
    """
    def make_prompt_2_mp(row): 
        sentence = row.get("sentence")
        context = str(row.get("-200+ tokens"))+ " "+str(row.get("utterance"))

        if has_ambig:
            label_constraints = ["yes", "no", "ambiguous"]
        else:
            label_constraints = ["yes", "no"]

        return f"""
            Does the speaker of the sentence refer to monetary policy, 
            given the context? Here, monetary policy is defined as actions the U.S. Federal
            Reserve may take such as adjusting the federal funds rate, 
            the money supply, or the discount rate.

            Label constraints: {label_constraints}

            {OUTPUT_FORMAT}

            Context: {context}\n
            Sentence: {sentence}

            JSON ouput:
            """

    run_generic_task(client, df, "task2", make_prompt_2_mp)

def run_task3(client, df, debug=False): 
    """
    Task 3: MP Context
    """
    def make_prompt_3_mp_context(row): 
        sentence = row.get("sentence")

        if has_ambig:
            label_constraints = ["yes", "no", "ambiguous"]
        else:
            label_constraints = ["yes", "no"]

        return f"""
            Given the sentence, do you need more context beyond the sentence to determine
            whether the sentence is about monetary policy? 
            Here, monetary policy is defined as actions the U.S. Federal Reserve 
            may take such as adjusting the federal funds rate, the money supply, or the discount rate.
            
            Label constraints: {label_constraints}

            {OUTPUT_FORMAT}

            Sentence: {sentence}

            JSON ouput:
            """
    
    run_generic_task(client, df, "task3", make_prompt_3_mp_context, debug)

def run_task4(client, df, debug=False): 
    def make_prompt_stance_nli(row): 
        sentence = row.get("sentence")
        context = str(row.get("-200+ tokens"))+ " "+str(row.get("utterance"))

        if has_ambig:  
            label_constraints = ["entailment", "contradiction", "neutral", "ambiguous"]
        else:
            label_constraints = ["entailment", "contradiction", "neutral"]
        return f"""
            Given the context, does the sentence entail, contradict, or have a neutral relationship to the hypothesis: 
            "I think we should tighten monetary policy"? 
            Here, tightening monetary policy is defined as actions the U.S. Federal Reserve may take 
            to increase the federal funds rate, such as reducing the money supply or raising the discount rate.\n
            
            Label constraints: {label_constraints}

            {OUTPUT_FORMAT}
            
            Context: {context}\n
            Sentence: {sentence}

            JSON ouput:
            """
    
    run_generic_task(client, df, "task4", make_prompt_stance_nli, debug)

def run_task5(client, df): 
    def make_prompt_5_stance_context(row): 
        sentence = row.get("sentence")

        if has_ambig:
            label_constraints = ["yes", "no", "ambiguous"]
        else:
            label_constraints = ["yes", "no"]

        return f"""
            Given the sentence, do you need more context beyond the sentence to determine
            whether the sentence entails, contradicts, or is unrelated to the hypothesis: 
            ``I think we should tighten monetary policy''? 
            Here, tightening monetary policy is defined as actions the 
            U.S. Federal Reserve may take to increase the federal funds rate, 
            such as reducing the money supply or raising the discount rate.
            
            Label constraints: {label_constraints}

            {OUTPUT_FORMAT}

            Sentence: {sentence}

            JSON ouput:
            """
    
    run_generic_task(client, df, "task5", make_prompt_5_stance_context) 

def load_and_run(client, is_dev): 
    # Load dataset 
    df = pd.read_csv(DATA_CSV)

    TASKS = ['1_opinion', '2_mp', '3_mp_context', '4_stance_nli', '5_stance_nli_context']
    for i in range(1, 6):
        colmn_name = TASKS[i-1]
        print(i, colmn_name)
        df_subset = df[df[colmn_name].notna()]
        print(len(df_subset))
        func = globals()[f"run_task{i}"]
        if is_dev:
            SUBSET = 2  
            func(client, df_subset.head(SUBSET)) 
        else: 
            func(client, df_subset) 

def _load_deepseek_client():
    """
    Following this description: https://api-docs.deepseek.com/
    """
    with open('keys/deepseek_v1.txt', "r") as file: 
        client = OpenAI(api_key=file.read(), base_url="https://api.deepseek.com")
    return client

if __name__ == "__main__":
    """
    As of Sept 1, 2025, I am using the DeepSeek V3.1 Release 
    (2025-08-21). 

    https://api-docs.deepseek.com/news/news250821
    """

    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", help="optional argument for dev development", action='store_true')
    parser.add_argument("--includes_ambiguous", help="optional argument for includes_ambiguous", action='store_true')
    args = parser.parse_args()

    has_ambig = args.includes_ambiguous
    is_dev = args.dev

    print("Is dev? ", is_dev)
    print("Including ambiguous category? ", has_ambig)

    print(f"MODEL={MODEL}")
    load_and_run(_load_deepseek_client(), is_dev)