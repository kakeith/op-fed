"""
This file runs the zero-shot GPT models for OpFed dataset. 

Developer: Katie Keith
""" 
from openai import OpenAI
import pandas as pd
import os, json, sys, argparse
from datetime import datetime
import time  
from tqdm import tqdm
from enum import Enum
from typing import Optional
from pathlib import Path


SLEEP_SECS = 0.1  # basic rate-limit
MODEL = None  # Will be set from command line args
DATA_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))), "data", "opfed_v1.csv")
# Should look something like kkeith/op-fed/data/opfed_v1.csv
print("DATA_CSV: ", DATA_CSV)

has_ambig = False
is_dev = False

schemas = {}
def make_schemas():
    """
    Make the schemas for the tasks.
    """
    schemas["yes_no_schema"]  = {
        "type": "json_schema",
        "json_schema": {
            "name": "SimpleYesNo",
            "schema": {
                "type": "object",
                "properties": {
                    "label": {"type": "string", "enum": ["yes", "no"]},
                    "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "explanation": {"type": "string"}
                },
                "required": ["label", "confidence", "explanation"],
                "additionalProperties": False
            },
            "strict": True
        }
    }
    schemas["yes_no_schema_ambig"]  = {
        "type": "json_schema",
        "json_schema": {
            "name": "YesNoAmbiguous",
            "schema": {
                "type": "object",
                "properties": {
                    "label": {"type": "string", "enum": ["yes", "no", "ambiguous"]},
                    "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "explanation": {"type": "string"}
                },
                "required": ["label", "confidence", "explanation"],
                "additionalProperties": False
            },
            "strict": True
        }
    }

    schemas["entailment_ambig"] = {
        "type": "json_schema",
        "json_schema": {
            "name": "Entailment",
            "schema": {
                "type": "object",
                "properties": {
                    "label": {"type": "string", "enum": ["entailment", "contradiction", "neutral", "ambiguous"]},
                    "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "explanation": {"type": "string"}
                },
                "required": ["label", "confidence", "explanation"],
                "additionalProperties": False
            },
            "strict": True
        }
    }

    # no ambigous 
    schemas["entailment"] = {
        "type": "json_schema",
        "json_schema": {
            "name": "Entailment",
            "schema": {
                "type": "object",
                "properties": {
                    "label": {"type": "string", "enum": ["entailment", "contradiction", "neutral"]},
                    "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "explanation": {"type": "string"}
                },
                "required": ["label", "confidence", "explanation"],
                "additionalProperties": False
            },
            "strict": True
        }
    }


def create_result_obj(uid: str, sent: str, response: str = None, error: Exception = None, context: str = None) -> dict:
    """Create a standardized result object for API responses."""
    obj = {
        "unique_id": uid,
        "sent": sent,
        MODEL: response if response else None,
        "error_message": str(error) if error else None
    }
    # Katie: For now, I don't want to save context. I trust this... 
    # if context is not None:
    #     obj["context"] = context
    return obj

def execute_api_call(client, prompt: str, uid: str, sent: str, response_format: dict, context: str = None) -> tuple[dict, bool]:
    """Execute API call with standardized error handling."""
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            response_format=response_format
        )
        return create_result_obj(uid, sent, resp.choices[0].message.content, context=context), True
    except Exception as e:
        return create_result_obj(uid, sent, error=e, context=context), False

def run_generic_task(client, df: pd.DataFrame, task_name: str, prompt_func, response_format: dict, include_context: bool = False):
    """Generic task runner to eliminate duplication across task functions."""
    folder = Path(task_name)
    folder.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M")
    fname = folder / f"{MODEL}_{timestamp}.jsonl"
    
    good = bad = 0
    
    with open(fname, "w") as f:
        for _, row in tqdm(df.iterrows(), total=len(df)):
            row = row.to_dict()
            uid = row.get("unique_id")
            sent = row.get("sentence")
            
            prompt = prompt_func(row)
            context = None
            if include_context:
                context = str(row.get('-200+ tokens'))+ " "+str(row.get("utterance"))
            
            obj, success = execute_api_call(client, prompt, uid, sent, response_format, context)
            
            if success:
                good += 1
            else:
                bad += 1
            
            f.write(json.dumps(obj) + "\n")
            time.sleep(SLEEP_SECS)
    
    print(f"Wrote to -> {fname}")
    print(f"Good output count={good}, Bad output count={bad}\n")

def run_task1(client, df): 
    def make_prompt_1_opinion(row): 
        sentence = row.get("sentence")
        prompt = f"""
            Is the author expressing an opinion in the sentence below? 
            Here, opinion is defined as the expression of a subjective perspective, recommendation, or position.
            Give a short explanation.\n
            Sentence: {sentence}
            """
        if is_dev:  
            print("Prompt: ", prompt)
        return prompt
    
    if has_ambig:
        run_generic_task(client, df, "task1", make_prompt_1_opinion, schemas["yes_no_schema_ambig"])
    else:
        if is_dev:
            print(schemas["yes_no_schema"])
        run_generic_task(client, df, "task1", make_prompt_1_opinion, schemas["yes_no_schema"])


def run_task2(client, df): 
    """
    Task 2: MP 
    """
    def make_prompt_2_mp(row): 
        sentence = row.get("sentence")
        context = str(row.get('-200+ tokens'))+ " "+str(row.get("utterance"))
        return f"""
            Does the speaker of the sentence refer to monetary policy, 
            given the context? Here, monetary policy is defined as actions the U.S. Federal
            Reserve may take such as adjusting the federal funds rate, 
            the money supply, or the discount rate.
            Give a short explanation.
            \n
            Context: {context}\n
            Sentence: {sentence}
            """
    if has_ambig:
        run_generic_task(client, df, "task2", make_prompt_2_mp, schemas["yes_no_schema_ambig"], include_context=True)
    else:
        run_generic_task(client, df, "task2", make_prompt_2_mp, schemas["yes_no_schema"], include_context=True)

def run_task3(client, df): 
    """
    Task 3: MP Context
    """
    def make_prompt_3_mp_context(row): 
        sentence = row.get("sentence")
        return f"""
            Given the sentence, do you need more context beyond the sentence to determine
            whether the sentence is about monetary policy? 
            Here, monetary policy is defined as actions the U.S. Federal Reserve 
            may take such as adjusting the federal funds rate, the money supply, or the discount rate.
            Give a short explanation.\n
            Sentence: {sentence}
            """
    
    if has_ambig:
        run_generic_task(client, df, "task3", make_prompt_3_mp_context, schemas["yes_no_schema_ambig"])
    else:
        run_generic_task(client, df, "task3", make_prompt_3_mp_context, schemas["yes_no_schema"])

def run_task4(client, df): 
    def make_prompt_stance_nli(row): 
        sentence = row.get("sentence")
        context = str(row.get('-200+ tokens'))+ " "+str(row.get("utterance"))
        return f"""
            Given the context, does the sentence entail, contradict, or have a neutral relationship to the hypothesis: 
            "I think we should tighten monetary policy"? 
            Here, tightening monetary policy is defined as actions the U.S. Federal Reserve may take 
            to increase the federal funds rate, such as reducing the money supply or raising the discount rate.\n
            Context: {context}\n
            Sentence: {sentence}
            """
    
    if has_ambig:
        run_generic_task(client, df, "task4", make_prompt_stance_nli, schemas["entailment_ambig"], include_context=True)
    else:
        run_generic_task(client, df, "task4", make_prompt_stance_nli, schemas["entailment"], include_context=True)

def run_task5(client, df): 
    def make_prompt_5_stance_context(row): 
        sentence = row.get("sentence")
        return f"""
            Given the sentence, do you need more context beyond the sentence to determine
            whether the sentence entails, contradicts, or is unrelated to the hypothesis: 
            ``I think we should tighten monetary policy''? 
            Here, tightening monetary policy is defined as actions the 
            U.S. Federal Reserve may take to increase the federal funds rate, 
            such as reducing the money supply or raising the discount rate.
            Give a short explanation.\n
            Sentence: {sentence}
            """
    if has_ambig:
        run_generic_task(client, df, "task5", make_prompt_5_stance_context, schemas["yes_no_schema_ambig"])
    else:
        run_generic_task(client, df, "task5", make_prompt_5_stance_context, schemas["yes_no_schema"])

def load_and_run(client, is_dev=False): 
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

def _load_gpt_client(): 
    # Load client
    with open('keys/openai_1.txt', "r") as file: 
        client = OpenAI(api_key=file.read())
    return client

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="open ai model name", type=str)
    parser.add_argument("--dev", help="optional argument for dev development", action='store_true')
    parser.add_argument("--includes_ambiguous", help="optional argument for includes_ambiguous", action='store_true')
    args = parser.parse_args()
    has_ambig = args.includes_ambiguous
    make_schemas()
    MODEL = args.model

    assert MODEL in ['gpt-5', 'gpt-5-nano'] #current options

    is_dev = args.dev
    print("Is dev? ", is_dev)
    print("Including ambiguous category? ", has_ambig)

    # MODEL = "gpt-5-nano"
    # print(f"MODEL={MODEL}")
    #https://platform.openai.com/docs/models/gpt-5-nano
    #gpt-5-nano-2025-08-27

    # Alternatively, run the full gpt 
    #MODEL = "gpt-5"
    #https://platform.openai.com/docs/models/gpt-5
    #look at the checkpoint from the dropdown
    #gpt-5-2025-08-07
    
    load_and_run(_load_gpt_client(), args.dev)