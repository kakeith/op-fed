"""
Developer: Alisa Kanganis 

This script runs the passive learning baseline (to compare to AL) 
"""

import os
import sys
import time
import math
import pandas as pd
from typing import List, Tuple, Dict, Set
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import (
    RobertaTokenizerFast, RobertaForSequenceClassification, Trainer, TrainingArguments, RobertaTokenizerFast, 
    AutoConfig, AutoTokenizer, ModernBertForSequenceClassification, ModernBertConfig
)
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score
from sklearn.metrics.pairwise import cosine_similarity
import scipy.stats
from torch.optim import AdamW
import yaml
from datetime import datetime
from collections import Counter


sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from utils import initialize_log, log_accuracy, random_query, extract_test_data


RUN_TYPE = "" # "_75-25"
MODEL = "roberta" # modern or roberta 
DATASET_NAME = "fomc"  # "mnli" or "fomc" or "stance"
TRAIN_FILEPATH = "/shared/25abk2/thesis/simulation_fomc_TDW/augmented_TDW_train_binary.csv"
TEST_FILEPATH = "/shared/25abk2/thesis/simulation_fomc_TDW/augmented_TDW_test_binary.csv"
# TRAIN_FILEPATH = "/shared/25abk2/thesis/stance_data/augmented_vast_train.csv"
# TEST_FILEPATH = "/shared/25abk2/thesis/stance_data/augmented_vast_test.csv"
# TRAIN_FILEPATH = "/shared/25abk2/thesis/stance_data/augmented_25-75_vast_train.csv"
# TEST_FILEPATH = "/shared/25abk2/thesis/stance_data/augmented_25-75_vast_test.csv"

# For model
DROPOUT = 0.1
NUM_LABELS = 2

# For training arguments
NUM_TRAIN_EPOCHS = 5
TRAIN_BATCH_SIZE = 50
EVAL_BATCH_SIZE = 50
EVAL_STRATEGY = "steps"
EVAL_STEPS = 50
METRIC_FOR_BEST_MODEL = "eval_f1"

# For trainer
EVAL_DATASET = "test"
LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.05
OPTIMIZER = "AdamW"
EARLY_STOPPING_PATIENCE = None

# For tokenizer
PADDING_SIDE = "right"
TRUNCATION_SIDE = "right"
PADDING = "max_length"
TRUNCATION = "only_first"
MAX_LENGTH = 512

dataset_config = {
    "mnli": {"text_column": "combined_text", "label_column": "label"},
    "fomc": {"text_column": "sentence", "label_column": "labels"},
    "stance": {"text_column": "text", "label_column": "labels"},
}

if torch.cuda.is_available():  # For NVIDIA CUDA devices
    device = torch.device('cuda')
    print("GPUs: Using CUDA device")
elif torch.backends.mps.is_available():  # For Apple M1, M2 chips
    device = torch.device('mps')
    print("GPUs: Using MPS device.")
else:
    device = torch.device('cpu')
    print("No GPUs available, using CPU.")


def my_compute_metrics(eval_pred: Tuple[torch.Tensor, torch.Tensor]) -> Dict[str, float]:
    """
    Computes evaluation metrics for a classification model.

    Args:
        eval_pred (Tuple[torch.Tensor, torch.Tensor]): A tuple containing model logits and true labels.

    Returns:
        Dict[str, float]: Dictionary with accuracy, recall, precision, and F1-score metrics.
    """
    print("compute metrics called")
    logits, labels = eval_pred # logits indicate model's confidence for each class
    predictions = torch.argmax(torch.tensor(logits), dim=-1)
    
    accuracy = accuracy_score(labels, predictions)
    recall = recall_score(labels, predictions, average="macro")
    precision = precision_score(labels, predictions, average="macro")
    f1 = f1_score(labels, predictions, average="macro")  
    
    results = {"eval_accuracy": accuracy, "eval_recall": recall, "eval_precision": precision, "eval_f1": f1}
    print(results)
    
    return results


def train_model(
    labeledSentences: List[str], 
    trainLabels: List[int], 
    testSentences: List[str],
    testLabels,
    output_dir="/shared/25abk2/thesis/AL_models/passive/roberta_saved_models/",
) -> List[int]:
    """
    Trains a RoBERTa model using labeled text data and evaluates it on a test set.

    Args:
        labeledSentences (List[str]): List of sentences used for training.
        trainLabels (List[int]): Corresponding labels for training sentences.
        testSentences (List[str]): List of sentences used for evaluation.
        output_dir (str): Directory where the trained model is saved.

    Returns:
        List[int]: Predicted labels for the test set.
    """
    print(f"First test sentence: {testSentences[:5]}")  # Print a sample

    if (MODEL == "roberta"):
        # Load the tokenizer and model
        tokenizer = RobertaTokenizerFast.from_pretrained(
            "roberta-large",
            padding_side=PADDING_SIDE,  # Pad sequences on the right
            truncation_side=TRUNCATION_SIDE,  # Truncate sequences on the right
        )

        # Load and customize the configuration
        config = AutoConfig.from_pretrained("roberta-large")
        config.num_labels = NUM_LABELS 
        config.hidden_dropout_prob = DROPOUT  
        config.attention_probs_dropout_prob = DROPOUT  
        config.problem_type = "single_label_classification"  
        config.torch_dtype = "float32"  

        # Load the model with the updated configuration
        model = RobertaForSequenceClassification.from_pretrained(
            "roberta-large",
            config=config, 
        ).to(device)
    
    elif (MODEL == "modern"):
        # Load the tokenizer and model
        tokenizer = AutoTokenizer.from_pretrained(
            "answerdotai/ModernBERT-base",
            padding_side=PADDING_SIDE,
            truncation_side=TRUNCATION_SIDE
        )

        # Load and customize the configuration
        config = ModernBertConfig()
        config.num_labels = NUM_LABELS 
        config.hidden_dropout_prob = DROPOUT  
        config.attention_probs_dropout_prob = DROPOUT  
        config.problem_type = "single_label_classification"  
        config.torch_dtype = "float32"  
        
        # Load the model with the updated configuration
        model = ModernBertForSequenceClassification.from_pretrained(
            "answerdotai/ModernBERT-base",
            config=config
        ).to(device)
        
    else:
        print(f"incompatible model: {MODEL}")
        exit(1)
    
    if (len(labeledSentences) < 100): # only print configurations once
        print(tokenizer)
        print(model.config)
        
    num_labeled = len(labeledSentences)
    print(f"Training new model on {num_labeled} instances...")

    # Convert data into Hugging Face dataset format and tokenize
    train_dataset = Dataset.from_dict({"text": labeledSentences, "labels": trainLabels})
    #train_dataset = train_dataset.rename_column("label", "labels")
    test_dataset = Dataset.from_dict({"text": testSentences, "labels": testLabels})
    #test_dataset = train_dataset.rename_column("label", "labels")
    
    print("Test Dataset Columns:", test_dataset.column_names)
    print("Train Dataset Columns:", train_dataset.column_names)

    def tokenize(batch):
        return tokenizer(batch['text'], padding=PADDING, truncation=TRUNCATION, max_length=MAX_LENGTH)

    train_dataset = train_dataset.map(tokenize, batched=True)
    test_dataset = test_dataset.map(tokenize, batched=True)

    # Define training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        # eval_strategy="steps",
        # eval_steps=50,
        save_strategy="steps",
        logging_dir=f"{output_dir}/{MODEL}_logs",
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        num_train_epochs=NUM_TRAIN_EPOCHS,
        weight_decay=WEIGHT_DECAY,
        save_total_limit=2,
        # metric_for_best_model=METRIC_FOR_BEST_MODEL,
        # greater_is_better=True,
        # load_best_model_at_end=True,
        label_names=["labels"]
    )
        
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    # Define Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        # tokenizer=tokenizer,
        compute_metrics=my_compute_metrics,
        optimizers=(optimizer, None),
        # callbacks=[EarlyStoppingCallback(early_stopping_patience=EARLY_STOPPING_PATIENCE)]  
    )
    
    # Train the model
    trainer.train()

    # # Save the model
    # model.save_pretrained(output_dir)
    # tokenizer.save_pretrained(output_dir)
    # print(f"Model saved to {output_dir}")

    # Get label predictions
    model.eval()
    predictions_test = []
    predictions_train = []

    for sentence in testSentences:
        inputs = tokenizer(sentence, return_tensors="pt", truncation=True, padding="max_length", max_length=512).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            pred_label = torch.argmax(outputs.logits, dim=-1).cpu().item()
        predictions_test.append(pred_label)

    for sentence in labeledSentences:
        inputs = tokenizer(sentence, return_tensors="pt", truncation=True, padding="max_length", max_length=512).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            pred_label = torch.argmax(outputs.logits, dim=-1).cpu().item()
        predictions_train.append(pred_label)

    return predictions_test, predictions_train


def main_workflow(run_id: int) -> None:
    """
    Executes the passive learning pipeline.

    This function:
    - Initializes the dataset and log files.
    - Loads the training and test datasets.
    - Trains the model using the entire training dataset without iterative selection.

    Returns:
        None
    """
    print("On run_id ", run_id)
    
    start_time = time.time()

    dataset_name = DATASET_NAME
    config = dataset_config[dataset_name]
    current_dir = os.path.dirname(os.path.abspath(__file__))

    passive_logs_dir = os.path.join(current_dir, "passive_logs")
    os.makedirs(passive_logs_dir, exist_ok=True)
    acc_log_filepath = os.path.join(passive_logs_dir, f"{dataset_name}_accuracy_passive.txt")
    f1macro_log_filepath = os.path.join(passive_logs_dir, f"{dataset_name}{RUN_TYPE}_f1-macro_passive_{run_id}.txt")
    f1micro_log_filepath = os.path.join(passive_logs_dir, f"{dataset_name}_f1-micro_passive_{run_id}.txt")

    # Define test and train data
    train_filepath = TRAIN_FILEPATH
    test_filepath = TEST_FILEPATH
    train_dataframe = pd.read_csv(train_filepath)
    test_dataframe = pd.read_csv(test_filepath)

    trainSentences = train_dataframe[config["text_column"]].tolist()
    trainLabels = train_dataframe[config["label_column"]].tolist()
    testSentences = test_dataframe[config["text_column"]].tolist()
    testLabels = test_dataframe[config["label_column"]].tolist()

    # Train the model 
    y_pred_test, y_pred_train = train_model(
        trainSentences, 
        trainLabels, 
        testSentences,
        testLabels,
        output_dir=f"/shared/25abk2/thesis/AL_models/passive/{MODEL}_saved_models/",
    )
    
    # Evaluate the model
    f1_macro_test = f1_score(testLabels, y_pred_test, average='macro')
    f1_macro_train = f1_score(trainLabels, y_pred_train, average='macro')

    print(f"Run {run_id}: full supervision metrics on {DATASET_NAME} dataset with {MODEL}")
    print(f"Test Set F1 Macro Score: {f1_macro_test}")
    print(f"Train Set F1 Macro Score: {f1_macro_train}")

    # # Log the accuracy
    # with open(acc_log_filepath, "w") as acc_log_file:
    #     acc_log_file.write(f"Final accuracy: {accuracy:.4f}\n")
        
    # Log the f1 macro score
    with open(f1macro_log_filepath, "w") as f1macro_log_file:
        f1macro_log_file.write(f"Final accuracy: {f1_macro_test:.4f}\n")
        
    # # Log the f1 micro score
    # with open(f1micro_log_filepath, "w") as f1micro_log_file:
    #     f1micro_log_file.write(f"Final accuracy: {f1_micro:.4f}\n")

    print(f"Passive training completed in {time.time() - start_time:.2f} seconds.")


if __name__ == "__main__":
    save_folder = "/shared/25abk2/thesis/AL_models/passive/passive_configs/"
    os.makedirs(save_folder, exist_ok=True)
    current_time = datetime.today().strftime('%Y-%m-%d_%H-%M-%S')
    yaml_filename = f"config_{current_time}.yaml"
    file_path = os.path.join(save_folder, yaml_filename)
    print(file_path)
    
    print("CURRENT TIME IS ", current_time)
    
    # Configuration dictionary
    config = {
        "RUN_TYPE": RUN_TYPE,
        "MODEL": MODEL,
        "DATASET_NAME": DATASET_NAME,
        "TRAIN_FILEPATH": TRAIN_FILEPATH,
        "TEST_FILEPATH": TEST_FILEPATH,

        # For model
        "DROPOUT": DROPOUT,
        "NUM_LABELS": NUM_LABELS,

        # For training arguments
        "NUM_TRAIN_EPOCHS": NUM_TRAIN_EPOCHS,
        "TRAIN_BATCH_SIZE": TRAIN_BATCH_SIZE,
        "EVAL_BATCH_SIZE": EVAL_BATCH_SIZE,
        "EVAL_STRATEGY": EVAL_STRATEGY,
        "EVAL_STEPS": EVAL_STEPS,
        "METRIC_FOR_BEST_MODEL": METRIC_FOR_BEST_MODEL,

        # For trainer
        "EVAL_DATASET": EVAL_DATASET,
        "LEARNING_RATE": LEARNING_RATE,
        "WEIGHT_DECAY": WEIGHT_DECAY,
        "OPTIMIZER": OPTIMIZER,
        "EARLY_STOPPING_PATIENCE": EARLY_STOPPING_PATIENCE,

        # For tokenizer
        "PADDING_SIDE": PADDING_SIDE,
        "TRUNCATION_SIDE": TRUNCATION_SIDE,
        "PADDING": MAX_LENGTH,
        "TRUNCATION": TRUNCATION,
        "MAX_LENGTH": MAX_LENGTH
    }

    # Save config to YAML file
    with open(file_path, "w") as file:
        yaml.dump(config, file, default_flow_style=False)

    print(f"Configuration saved to {file_path}")
    
    # main_workflow()

    num_runs = 5
    for run_id in range(1, num_runs + 1):
        main_workflow(run_id)