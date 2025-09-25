"""
Claude 4.1 

Here's a tutorial on text classification: 
https://github.com/anthropics/anthropic-cookbook/blob/main/skills/classification/guide.ipynb

I am following their guidance and using XML tags 
https://docs.anthropic.com/en/docs/build-with-claude/prompt-engineering/use-xml-tags
"""
from __future__ import annotations
import os, json, time, argparse, sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Any
import pandas as pd
from tqdm import tqdm
from anthropic import Anthropic
import textwrap

# --- Configuration ---
MODEL = "claude-4-1"
MODEL_CHECKPOINT = "claude-opus-4-1-20250805"
MAX_TOKENS = 4096 
TEMPERATURE = 0.0
SLEEP_SECS = 0.1  # basic rate-limit
DATA_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))), "data", "opfed_v1.csv")
# Should look something like kkeith/op-fed/data/opfed_v1.csv
print("DATA_CSV: ", DATA_CSV)

is_dev = False

TASKS = [
    "1_opinion",
    "2_mp",
    "3_mp_context",
    "4_stance_nli",
    "5_stance_nli_context",
]

XML_RESPONSE = """Respond in this exact XML format:
<response>
<category>Your predicted label here</category>
<explanation>Include a very short one-sentence explanation of why you made this classification decision.</explanation>
<confidence_score>Include a numerical confidence score between 0 and 1</confidence_score>
</response>"""

schemas = {}

def make_schemas(includes_ambiguous: bool = False):
    """
    Updates the schemas dictionary with the task-specific schemas.

    includes_ambiguous: bool = False -> Whether the schema includes an ambiguous category. 
    """
    print("Including ambiguous category? ", includes_ambiguous)
    schemas["task1"] = textwrap.dedent("""
    <category> 
        <label>Opinion</label>
        <content> A subjective perspective, recommendation, or position.</content> 
    </category> 
    <category> 
        <label>No opinion</label>
        <content> NOT an opinion. 
        </content> 
    </category> 
    """)
    if includes_ambiguous:
        schemas["task1"] += textwrap.dedent("""
        <category> 
            <label>Ambiguous</label> 
            <content>Ambiguous as to the label.
            </content> 
        </category> 
        """)

    schemas["task2"] = textwrap.dedent("""
        <category> 
            <label>Monetary Policy</label>
            <content>Actions the U.S. Federal Reserve may take such as adjusting the federal funds rate, 
                the money supply, or the discount rate.</content> 
        </category> 
        <category> 
            <label>Not Monetary Policy</label>
            <content>NOT related to monetary policy. 
            </content> 
        </category> 
        """)
    if includes_ambiguous:
        schemas["task2"] += textwrap.dedent("""
        <category> 
            <label>Ambiguous</label> 
            <content>Ambiguous as to the label. 
            </content> 
        </category> 
        """)

    schemas["task3"] = textwrap.dedent("""
        <category> 
            <label>More context</label>
            <content>We need more context beyond the sentence to determine
                whether the sentence is about monetary policy.
                Here, monetary policy is defined as actions the U.S. Federal Reserve 
                may take such as adjusting the federal funds rate, the money supply, or the discount rate.</content> 
        </category> 
        <category> 
            <label>Context sufficient</label>
            <content>We DO NOT need more context beyond the sentence. 
            </content> 
        </category> 
        """)

    schemas["task4"] = textwrap.dedent("""
        <category> 
            <label>Entail</label>
            <content>Given the context, the target sentence and the hypothesis sentence  
                "I think we should tighten monetary policy" have an entailment relationship.</content> 
        </category> 
        <category> 
            <label>Contradict</label>
            <content> 
            Given the context, the target sentence and the hypothesis sentence  
            "I think we should tighten monetary policy" have a contradiction relationship.
            </content> 
        </category> 
        <category> 
            <label>Neutral</label>
            <content>
            Given the context, the target sentence and the hypothesis sentence  
            "I think we should tighten monetary policy" have a neutral relationship. 
            </content> 
        </category> 
        """)
    if includes_ambiguous:
        schemas["task4"] += textwrap.dedent("""
        <category> 
            <label>Ambiguous</label> 
            <content>Ambiguous as to the label. 
            </content> 
        </category> 
        """)

    schemas["task5"] = textwrap.dedent("""
        <category> 
            <label>More context</label>
            <content>We need more context beyond the sentence to determine
                whether the sentence entails, contradicts, or is unrelated to the hypothesis: 
                ``I think we should tighten monetary policy''.</content> 
        </category> 
        <category> 
            <label>Context sufficient</label>
            <content>We DO NOT need more context beyond the sentence. 
            </content> 
        </category> 
        """)


def _load_anthropic_key() -> str:
    alt = Path("keys/anthropic_1.txt")
    if alt.exists():
        return alt.read_text().strip()
    raise RuntimeError("Set ANTHROPIC_API_KEY or create keys/anthropic_1.txt with your key.")

def make_client() -> Anthropic:
    return Anthropic(api_key=_load_anthropic_key())

def create_result_obj(uid: str, sent: str, response: str = None, error: Exception = None) -> Dict[str, Any]:
    """Create a standardized result object for API responses."""
    return {
        "unique_id": uid,
        "sent": sent,
        MODEL: response if response else None,
        "error_message":  str(error) if error else None
    }

def execute_api_call(client: Anthropic, prompt: str, uid: str, sent: str) -> Dict[str, Any]:
    """Execute API call with standardized error handling."""
    try:
        response = client.messages.create(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
            model=MODEL_CHECKPOINT
        )
        return create_result_obj(uid, sent, response.content[0].text.strip()), True
    except Exception as e:
        return create_result_obj(uid, sent, error=e), False

def create_sentence_only_prompt(categories: str, sentence: str, task_description: str = "You will classify the sentence into one of the following categories:") -> str:
    """Create a prompt template for sentence-only classification tasks."""
    return textwrap.dedent("""
        {task_description} 
        <categories>
            {categories}
        </categories>

        Here is the sentence
        <sentence>
            {sentence}
        </sentence>

        {xml_response}
        """).format(
            task_description=task_description,
            categories=categories,
            sentence=sentence,
            xml_response=XML_RESPONSE
        )

def create_sentence_with_context_prompt(categories: str, sentence: str, context: str, task_description: str = "You will classify the target sentence into one of the following categories given the context:") -> str:
    """Create a prompt template for sentence+context classification tasks."""
    return textwrap.dedent("""
        {task_description} 
        <categories>
            {categories}
        </categories>

        Here is the context: 
        <context>
            {context}
        </context>

        Here is the target sentence:
        <sentence>
            {sentence}
        </sentence>

        {xml_response}
        """).format(
            task_description=task_description,
            categories=categories,
            context=context,
            sentence=sentence,
            xml_response=XML_RESPONSE
        )

def run_generic_task(client: Anthropic, df: pd.DataFrame, task_name: str, prompt_func, print_only: bool = False):
    """Generic task runner to eliminate duplication across task functions.
    
    Args:
        prompt_func: Function that takes a row dict and returns a prompt string
    """
    if not print_only:
        folder = Path(task_name)
        folder.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M")
        out_path = folder / f"{MODEL}_{timestamp}.jsonl"
    else:
        out_path = Path("blah.jsonl")
    
    good = bad = 0
    
    with out_path.open("w") as f:
        for _, row in tqdm(df.iterrows(), total=len(df)):
            row = row.to_dict()
            uid = row.get("unique_id")
            sent = row.get("sentence")
            
            prompt = prompt_func(row)
            if print_only:
                print(prompt)
            
            obj, success = execute_api_call(client, prompt, uid, sent)
            
            if success:
                good += 1
            else:
                bad += 1
                if print_only:
                    print(f"An error occurred: {obj['error_message']}")
            
            if not print_only:
                f.write(json.dumps(obj) + "\n")
            else:
                print(obj)
            
            time.sleep(SLEEP_SECS)
    
    if not print_only:
        print(f"Wrote to -> {out_path}")
    print(f"Good output count={good}, Bad output count={bad}\n")


# Task-specific things 
def run_task1(client: Anthropic, df: pd.DataFrame) -> None:
    def make_prompt_1_opinion(row): 
        prompt = create_sentence_only_prompt(schemas["task1"], row.get("sentence"))
        if is_dev:
            print("Prompt: ", prompt)
        return prompt

    run_generic_task(client, df, "task1", make_prompt_1_opinion)

def run_task2(client: Anthropic, df: pd.DataFrame, print_only=False) -> None:
    """
    print_only == True -> For debugging, print instead of writing to file 
    """
    def make_prompt_2_mp(row): 
        sent = row.get("sentence")
        context = str(row.get('-200+ tokens'))+ " "+str(row.get("utterance"))
        return create_sentence_with_context_prompt(schemas["task2"], sent, context)

    run_generic_task(client, df, "task2", make_prompt_2_mp, print_only)

def run_task3(client: Anthropic, df: pd.DataFrame) -> None:
    def make_prompt_3(row): 
        return create_sentence_only_prompt(schemas["task3"], row.get("sentence"))
    
    run_generic_task(client, df, "task3", make_prompt_3)

def run_task4(client: Anthropic, df: pd.DataFrame) -> None:
    def make_prompt_4(row): 
        sent = row.get("sentence")
        context = str(row['-200+ tokens'])+ " "+str(row["utterance"])
        return create_sentence_with_context_prompt(schemas["task4"], sent, context, "You are preforming an NLI classification task. \nYou will classify the target sentence into one of the following categories given the context:")

    run_generic_task(client, df, "task4", make_prompt_4)

def run_task5(client: Anthropic, df: pd.DataFrame) -> None:
    def make_prompt_5(row): 
        return create_sentence_only_prompt(schemas["task5"], row.get("sentence"))
    
    run_generic_task(client, df, "task5", make_prompt_5)


# -- Orchestrator --- 

def load_and_run(is_dev):
    client = make_client()
    df = pd.read_csv(DATA_CSV)

    for i, task_col in enumerate(TASKS, start=1):
        if task_col not in df.columns:
            print(f"[warn] Column missing in CSV: {task_col}")
            continue
        df_subset = df[df[task_col].notna()]
        print(f"Task{i} {task_col}: running on {len(df_subset)} rows…")
        func = globals()[f"run_task{i}"]
        if is_dev: 
            SUBSET = 2
            func(client, df_subset.head(SUBSET))
        else: 
            func(client, df_subset)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", help="optional argument for dev development", action='store_true')
    # If you want to include the ambiguous category in the schema, use this flag
    parser.add_argument("--includes_ambiguous", help="optional argument for includes_ambiguous", action='store_true')
    args = parser.parse_args()
    is_dev = args.dev
    print("Is dev? ", is_dev)
    print(f"MODEL={MODEL}")
    make_schemas(args.includes_ambiguous)
    load_and_run(is_dev)
