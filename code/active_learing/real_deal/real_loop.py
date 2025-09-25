"""
Developer: Alisa Kanganis 

This was the script run for the human AL loop to create Op-Fed. 
"""

from typing import List, Tuple, Dict, Set
import re
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, confusion_matrix
import sys
import os
from concurrent.futures import ProcessPoolExecutor
import time
import torch
from torch.utils.data import DataLoader
from transformers import (
    RobertaTokenizerFast, RobertaForSequenceClassification, Trainer, TrainingArguments, RobertaTokenizerFast, 
    AutoConfig, AutoTokenizer, ModernBertForSequenceClassification, ModernBertConfig
)
from torch.optim import AdamW
from datasets import Dataset
import multiprocessing
import math
import torch.nn.functional as F
import yaml
from datetime import datetime
import numpy as np
from collections import Counter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from utils import initialize_log, log_accuracy, random_query, extract_test_data

BATCH_NUMBER = 0
RUN_TYPE = "" 
MODEL = "modern"
DATASET_NAME = "transcript"  # "stance" or "transcript"
TRAIN_FILEPATH = "thesis/transcripts_cornell/TESTING_ALL_SAMPLES_train.csv"
TEST_FILEPATH = "thesis/transcripts_cornell/TESTING_ALL_SAMPLES_test.csv"

BATCH_SIZE = 150
ANNOTATION_BUDGET = 1050

print("RUN_TYPE: ", RUN_TYPE)
print("MODEL: ", MODEL)
print("DATASET_NAME: ", DATASET_NAME)
print("TRAIN_FILEPATH: ", TRAIN_FILEPATH)
print("TEST_FILEPATH: ", TEST_FILEPATH)
print("BATCH_SIZE: ", BATCH_SIZE)
print("ANNOTATION_BUDGET: ", ANNOTATION_BUDGET)

# For model
DROPOUT = 0.1
NUM_LABELS = 2

# For training arguments
NUM_TRAIN_EPOCHS = 5
TRAIN_BATCH_SIZE = 50

# For trainer
LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.05
OPTIMIZER = "AdamW"

# For tokenizer
PADDING_SIDE = "right"
TRUNCATION_SIDE = "right"
PADDING = "max_length"
TRUNCATION = "only_first"
MAX_LENGTH = 512

dataset_config = {
    "stance": {"text_column": "text", "label_column": "labels"},
    "transcript": {"text_column": "selected_sentence", "label_column": "labels"},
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
    

def train_model(
    labeledSentences: List[str], 
    trainLabels: List[int], 
    output_dir="/shared/25abk2/thesis/AL_models/real_deal/modern_saved_models/",
) -> RobertaForSequenceClassification:
    """
    Trains a modernBERT model on labeled sentences.

    Args:
        labeledSentences (List[str]): List of sentences for training.
        trainLabels (List[int]): List of labels for training.
        output_dir (str): Directory where the trained model will be saved.

    Returns:
        RobertaForSequenceClassification: the trained model.
    """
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
    
    if (len(labeledSentences) < 100): # only print configurations once
        print(tokenizer)
        print(model.config)
        
    print(f"Training new model on {len(labeledSentences)} instances...")

    # Convert data into Hugging Face dataset format and tokenize
    train_dataset = Dataset.from_dict({"text": labeledSentences, "labels": trainLabels})

    def tokenize(batch):
        return tokenizer(batch['text'], padding=PADDING, truncation=TRUNCATION, max_length=MAX_LENGTH)

    train_dataset = train_dataset.map(tokenize, batched=True)

    # Define training arguments    
    training_args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="no",
        save_strategy="no",
        logging_dir=f"{output_dir}/{MODEL}_logs",
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        num_train_epochs=NUM_TRAIN_EPOCHS,
        weight_decay=WEIGHT_DECAY,
        save_total_limit=2,
    )

    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    # Define Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        optimizers=(optimizer, None),
    )
    
    # Train the model
    trainer.train()

    # Save model and tokenizer
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Model and tokenizer saved to {output_dir}")

    return model


def calculate_entropy(probabilities: Dict[str, List[float]]) -> Dict[str, float]:
    """
    Calculates the entropy for a set of probabilities associated with unique IDs.

    Entropy is a measure of uncertainty in probability distributions and is calculated using the formula:
        H(p) = -sum(p_i * log(p_i))
    where p_i represents the probability of the i-th class.

    Args:
        probabilities (Dict[str, List[float]]): 
            A dictionary where keys are unique IDs and values are lists of probabilities for each 
            class predicted by a classifier.

    Returns:
        Dict[str, float]: 
            A dictionary where keys are unique IDs and values are the calculated entropy for each instance.
    """
    unique_ids = list(probabilities.keys())
    
    prob_array = np.array(list(probabilities.values()))
    prob_array = np.clip(prob_array, 1e-9, 1) # avoid division by 0
    
    entropy_values = -np.sum(prob_array * np.log2(prob_array), axis=1)  
    
    return dict(zip(unique_ids, entropy_values))


def predict_proba(
    model: RobertaForSequenceClassification, 
    tokenizer: RobertaTokenizerFast, 
    df: pd.DataFrame, 
    text_column: str,
    batch_size: int = 64
) -> Dict[str, List[float]]:
    """
    Predicts probability distributions for a given text column using a trained model.

    Args:
        model (RobertaForSequenceClassification): Trained RoBERTa model for classification.
        tokenizer (RobertaTokenizerFast): Tokenizer for processing text.
        df (pd.DataFrame): Dataframe containing text instances.
        text_column (str): Name of the column containing text data.

    Returns:
        Dict[str, List[float]]: Dictionary mapping unique instance identifiers to predicted probability distributions.
    """
    model = model.to(device)
    model.eval()
    
    all_probs = {}
    
    iter = 1
    for start in range(0, len(df), batch_size):
        print(f"predict proba batch {iter}... ")
        end = start + batch_size
        batch_df = df.iloc[start:end]
        texts = batch_df[text_column].tolist()
        uids = batch_df["unique_id"].tolist()
    
        # Tokenize inputs 
        inputs = tokenizer(texts, padding=PADDING, truncation=True, max_length=MAX_LENGTH, return_tensors="pt").to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
            probs = F.softmax(outputs.logits, dim=-1).cpu().numpy()
            
        # Map each uid to its probability vector
        for uid, prob in zip(uids, probs):
            all_probs[uid] = prob
        
        # Free memory
        del inputs, outputs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        iter = iter + 1
    
    return all_probs


def select_seed(input_csv_path: str, output_csv_path: str, seed: int = 42):
    """
    Given the entire CSV file, select 150 uniform random rows and save them to a new CSV.

    Args:
        input_csv_path (str): Path to the full dataset CSV.
        output_csv_path (str): Path where the sampled CSV should be saved.
        seed (int, optional): Random seed for reproducibility. Defaults to 42.
    """
    df = pd.read_csv(input_csv_path)
    
    # Sample 150 rows uniformly at random
    seed_df = df.sample(n=150, random_state=seed)
    
    # Save to new CSV
    seed_df.to_csv(output_csv_path, index=False)
    print(f"Seed file with 150 rows saved to: {output_csv_path}")


def get_labels(csv_path: str) -> Tuple[List[int], List[str], List[str], object]:
    """
    Process a CSV of labeled samples and determine cumulative labels based on majority voting.
        - for each row (unique_id):
            - if at least 2/3 labels are "yes" --> cumulative_label is 0
            - if at least 2/3 labels are "no" --> cumulative_label is 1
            - if at least 2/3 labels are "ambiguous" --> ignore this row 

    Inputs:
        csv_path (str): Path to the CSV file with columns: unique_id, selected_sentence, label1, 
        label2, label3

    Returns:
        cumulative_labels (List[int]): Final labels (0 or 1) for training
        cumulative_sentences (List[str]): Corresponding sentences for training
        current_labeled_pool (List[str]): List of unique_ids that were used
    """
    df = pd.read_csv(csv_path)
    
    cumulative_labels = []
    cumulative_sentences = []
    current_labeled_pool = []

    for _, row in df.iterrows():
        uid = row["unique_id"]
        sentence = row["selected_sentence"]
        labels = [row["label1"], row["label2"], row["label3"]]

        label_counts = Counter(labels)

        if label_counts["ambiguous"] >= 2:
            continue
        elif label_counts["yes"] >= 2:
            cumulative_labels.append(0)
        elif label_counts["no"] >= 2:
            cumulative_labels.append(1)
        else:
            # In case of no majority, skip
            continue

        cumulative_sentences.append(sentence)
        current_labeled_pool.append(uid)

    # Print stats
    print(f"Total usable labeled samples: {len(cumulative_labels)}")
    label_distribution = Counter(cumulative_labels)
    print("Label Distribution:")
    for label, count in sorted(label_distribution.items()):
        label_name = "yes" if label == 0 else "no"
        print(f"  Label {label} ({label_name}): {count} samples")

    return cumulative_sentences, current_labeled_pool, current_labeled_pool


def acquisition_function(
    batch_number: int,
    previous_batch: str,
    all_samples_csv: str,
    text_column: str,
    output_csv_path: str,
    batch_size: int = BATCH_SIZE,
) -> None:
    """
    Perform entropy-based acquisition on the *unlabeled* pool by excluding current labeled pool.

    Args:
        batch_number (int): Day/batch of annotations.
        previous_batch (str): Path to CSV containing all labeled samples so far.
        all_samples_csv (str): Path to CSV containing all transcript sentences.
        text_column (str): Name of the text column in the CSV.
        output_csv_path (str): Path to save the next batch of selected samples.
        batch_size (int): Number of new instances to select.
    """
    print("Starting acquisition function...")
    
    # Extract all labels and sentences from cumulative labeled batches 
    # Get the unique_ids of the current labeled pool 
    cumulative_sentences, cumulative_labels, current_labeled_pool = get_labels(previous_batch)
    
    # Get the unlabeled pool
    df = pd.read_csv(all_samples_csv)
    unlabeled_pool_df = df[~df['unique_id'].isin(current_labeled_pool)]
    print(f"Labeled pool size: {len(current_labeled_pool)}")
    print(f"Unlabeled pool size: {len(unlabeled_pool_df)}")

    # Define tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        "answerdotai/ModernBERT-base",
        padding_side=PADDING_SIDE,
        truncation_side=TRUNCATION_SIDE
    )
    
    # Train model on all labeled samples so far
    model = train_model(
        labeledSentences=cumulative_sentences, 
        trainLabels=cumulative_labels, 
        output_dir=f"/shared/25abk2/thesis/AL_models/entropy/{MODEL}_saved_models_batch_{batch_number}/",
    )

    print("Predicting probabilities...")
    uniqueID_to_probabilities = predict_proba(model, tokenizer, unlabeled_pool_df, text_column)

    print("Calculating entropy...")
    uniqueID_to_entropies = calculate_entropy(uniqueID_to_probabilities)

    # Select top batch_size samples with highest entropy from the transcript csv 
    selected_ids = sorted(uniqueID_to_entropies, key=uniqueID_to_entropies.get, reverse=True)[:batch_size]
    selected_df = df[df['unique_id'].isin(selected_ids)]

    selected_df.to_csv(output_csv_path, index=False)
    print(f"Saved top {batch_size} entropy samples to: {output_csv_path}")


if __name__ == "__main__":
    
    save_folder = "/shared/25abk2/thesis/AL_models/entropy/entropy_configs/"
    os.makedirs(save_folder, exist_ok=True)
    current_time = datetime.today().strftime('%Y-%m-%d_%H-%M-%S')
    yaml_filename = f"config_{current_time}.yaml"
    file_path = os.path.join(save_folder, yaml_filename)
    print(file_path)
    
    print("CURRENT TIME IS ", current_time)
    
    # Configuration dictionary
    config = {
        "BATCH_NUMBER": BATCH_NUMBER,
        "RUN_TYPE": RUN_TYPE,
        "MODEL": MODEL,
        "DATASET_NAME": DATASET_NAME,
        "TRAIN_FILEPATH": TRAIN_FILEPATH,
        "TEST_FILEPATH": TEST_FILEPATH,
        "BATCH_SIZE_FOMC": BATCH_SIZE,
        "ANNOTATION_BUDGET_FOMC": ANNOTATION_BUDGET,

        # For model
        "DROPOUT": DROPOUT,
        "NUM_LABELS": NUM_LABELS,

        # For training arguments
        "NUM_TRAIN_EPOCHS": NUM_TRAIN_EPOCHS,
        "TRAIN_BATCH_SIZE": TRAIN_BATCH_SIZE,

        # For trainer
        "LEARNING_RATE": LEARNING_RATE,
        "WEIGHT_DECAY": WEIGHT_DECAY,
        "OPTIMIZER": OPTIMIZER,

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
    
    # FOR DAY 1
    select_seed(
        input_csv_path="thesis/transcripts_cornell/TESTING_ALL_SAMPLES_train.csv",
        output_csv_path="/shared/25abk2/thesis/AL_models/real_deal/csv_files/seed_sample.csv"
    )
    exit()
    
    # FOR DAYS 2-7
    
    # all cumulative previous batches 
    prev_batch = ""
    
    next_batch = acquisition_function(
        previous_batch=prev_batch,
        all_samples_csv="thesis/transcripts_cornell/TESTING_ALL_SAMPLES_train.csv",
        text_column=dataset_config["text_column"],
        output_csv_path=f"/shared/25abk2/thesis/AL_models/real_deal/csv_files/batch_{BATCH_NUMBER}.csv",
        batch_size=BATCH_SIZE,
    )