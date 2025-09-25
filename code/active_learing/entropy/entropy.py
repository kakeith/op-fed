"""
Developer: Alisa Kanganis 

This script runs the max entropy algorithm for the active learning loop 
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

# RobertaForSequenceClassification implicitly extracts CLS token 
# Final logits correspond to CLS token
# https://github.com/huggingface/transformers/blob/3ee431dd4c720e67e35a449b453d3dc2b15ccfff/src/transformers/modeling_roberta.py#L539

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from utils import initialize_log, log_accuracy, random_query, extract_test_data

RUN_TYPE = "" # "_75-25"
MODEL = "modern"
DATASET_NAME = "stance"  # "mnli" or "fomc" or "stance"
# TRAIN_FILEPATH = "/shared/25abk2/thesis/simulation_fomc_TDW/augmented_TDW_train_binary.csv"
# TEST_FILEPATH = "/shared/25abk2/thesis/simulation_fomc_TDW/augmented_TDW_test_binary.csv"
# TRAIN_FILEPATH = "/shared/25abk2/thesis/stance_data/augmented_vast_train.csv"
# TEST_FILEPATH = "/shared/25abk2/thesis/stance_data/augmented_vast_test.csv"
TRAIN_FILEPATH = "/shared/25abk2/thesis/stance_data/augmented_25-75_vast_train.csv"
TEST_FILEPATH = "/shared/25abk2/thesis/stance_data/augmented_25-75_vast_test.csv"
# TRAIN_FILEPATH = "thesis/transcripts_cornell/TESTING_ALL_SAMPLES_train.csv"
# TEST_FILEPATH = "thesis/transcripts_cornell/TESTING_ALL_SAMPLES_test.csv"

BATCH_SIZE_FOMC = 150
ANNOTATION_BUDGET_FOMC = 1050
LIMITED = False

print("RUN_TYPE: ", RUN_TYPE)
print("MODEL: ", MODEL)
print("DATASET_NAME: ", DATASET_NAME)
print("TRAIN_FILEPATH: ", TRAIN_FILEPATH)
print("TEST_FILEPATH: ", TEST_FILEPATH)
print("BATCH_SIZE: ", BATCH_SIZE_FOMC)
print("ANNOTATION_BUDGET: ", ANNOTATION_BUDGET_FOMC)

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
    "all_testing": {"text_column": "selected_sentence", "label_column": "labels"},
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
    Computes evaluation metrics for model predictions, including accuracy, recall, precision, and F1 score.

    Args:
        eval_pred (Tuple[torch.Tensor, torch.Tensor]): A tuple containing model logits and true labels.

    Returns:
        Dict[str, float]: A dictionary with accuracy, recall, precision, and F1 scores.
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
    testLabels: List[str],
    output_dir="/shared/25abk2/thesis/AL_models/entropy/roberta_saved_models/",
) -> Tuple[List[int], RobertaForSequenceClassification]:
    """
    Trains a RoBERTa model on labeled sentences and evaluates it on test sentences.

    Args:
        labeledSentences (List[str]): List of sentences for training.
        trainLabels (List[int]): List of labels for training.
        testSentences (List[str]): List of sentences for testing.
        output_dir (str): Directory where the trained model will be saved.

    Returns:
        Tuple[List[int], RobertaForSequenceClassification]: Predicted labels for the test set and the trained model.
    """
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
    test_dataset = Dataset.from_dict({"text": testSentences, "labels": testLabels})

    def tokenize(batch):
        return tokenizer(batch['text'], padding=PADDING, truncation=TRUNCATION, max_length=MAX_LENGTH)

    train_dataset = train_dataset.map(tokenize, batched=True)
    test_dataset = test_dataset.map(tokenize, batched=True)

    # Define training arguments    
    training_args = TrainingArguments(
        output_dir=output_dir,
        # eval_strategy=EVAL_STRATEGY,
        # eval_steps=EVAL_STEPS,
        save_strategy=EVAL_STRATEGY,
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
        # label_names=["labels"]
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

    # Save the model
    # model.save_pretrained(output_dir)
    # tokenizer.save_pretrained(output_dir)
    # print(f"Model saved to {output_dir}")

    # Get label predictions
    model.eval()
    predictions = []
    for sentence in testSentences:
        inputs = tokenizer(sentence, return_tensors="pt", truncation=True, padding=PADDING, max_length=MAX_LENGTH).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            pred_label = torch.argmax(outputs.logits, dim=-1).cpu().item()
        predictions.append(pred_label)

    return predictions, model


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

    # uniqueID_to_entropies = {}
    # for uniqueID, prob_list in probabilities.items():
    #     entropy = 0
    #     print(prob_list)
    #     for prob in prob_list:
    #         # Avoid dividing by zero
    #         if prob > 0:  
    #             entropy += prob * math.log(prob, 2) 
    #     uniqueID_to_entropies[uniqueID] = -entropy 
        
    # return uniqueID_to_entropies


def predict_proba_v1(
    model: RobertaForSequenceClassification, 
    tokenizer: RobertaTokenizerFast, 
    df: pd.DataFrame, 
    text_column: str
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
    # Ensure model is moved to CPU
    # model = model.to("cpu")
    model = model.to(device)
    
    # Tokenize inputs and move to CPU
    # inputs = tokenizer(df[text_column].tolist(), padding=PADDING, truncation=True, max_length=MAX_LENGTH, return_tensors="pt").to("cpu")
    inputs = tokenizer(df[text_column].tolist(), padding=PADDING, truncation=True, max_length=MAX_LENGTH, return_tensors="pt").to(device)
    
    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = F.softmax(outputs.logits, dim=-1).cpu().numpy()
    
    # Free memory
    del inputs, outputs, model_cpu
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    return {uid: prob for uid, prob in zip(df["unique_id"], probabilities.tolist())}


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
    # Ensure model is moved to CPU
    # model = model.to("cpu")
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
    
        # Tokenize inputs and move to CPU
        # inputs = tokenizer(df[text_column].tolist(), padding=PADDING, truncation=True, max_length=MAX_LENGTH, return_tensors="pt").to("cpu")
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

def print_confusion_matrix(testLabels, y_pred):
    # Compute Confusion Matrix
    cm = confusion_matrix(testLabels, y_pred)

    # Extract TP, FP, FN
    if cm.shape == (2,2):  # Ensure binary classification
        TP_1 = cm[1, 1]  # True Positives for Label 1
        FP_1 = cm[0, 1]  # False Positives for Label 1
        FN_1 = cm[1, 0]  # False Negatives for Label 1

        TP_0 = cm[0, 0]  # True Positives for Label 0
        FP_0 = cm[1, 0]  # False Positives for Label 0
        FN_0 = cm[0, 1]  # False Negatives for Label 0
    else:
        TP_1 = FP_1 = FN_1 = TP_0 = FP_0 = FN_0 = "N/A"
    print(f"TP (Label 1): {TP_1}, FP (Label 1): {FP_1}, FN (Label 1): {FN_1}")
    print(f"TP (Label 0): {TP_0}, FP (Label 0): {FP_0}, FN (Label 0): {FN_0}")
    

def seed_labeling(
    current_unlabeled_pool: List[str], 
    initial_unlabeled_pool: List[str], 
    testSentences: List[str], 
    testLabels: List[str], 
    df: pd.DataFrame,
    text_column: str,
    label_column: str,
    accuracy_log_file: str,
    f1macro_log_file: str,
    f1micro_log_file: str,
    batch_size: int
) -> Tuple[List[str], List[str], List[str], RobertaForSequenceClassification]:
    """
    Performs seed labeling and initial training.

    Args:
        current_unlabeled_pool (List[str]): The current pool of unlabeled data.
        initial_unlabeled_pool (List[str]): The initial pool of unlabeled data.
        testSentences (List[str]): List of test sentences.
        testLabels (List[str]): List of test labels.
        df (pd.DataFrame): DataFrame containing the dataset.
        text_column (str): The column name containing the text data.
        label_column (str): The column name containing the label data.
        accuracy_log_file (str): Path to log accuracy metrics.
        f1macro_log_file (str): Path to log F1 macro scores.
        f1micro_log_file (str): Path to log F1 micro scores.
        batch_size (int): The number of instances to label in each batch.

    Returns:
        Tuple[List[int], List[str], List[str], RobertaForSequenceClassification]: 
            - List of assigned labels for the seed instances.
            - List of labeled sentences.
            - Updated unlabeled pool after selection.
            - Trained RoBERTa model.
    """
    # Perform seed labeling
    selectedIDs, selectedSentences, selectedLabels = random_query(current_unlabeled_pool, batch_size, df, text_column, label_column)

    # Print label distribution in the seed batch
    label_distribution = Counter(selectedLabels)
    print("\nLabel Distribution in the Seed Batch:")
    for label, count in label_distribution.items():
        print(f"Label {label}: {count} instances")

    # Remove selected IDs from unlabeled pool
    current_unlabeled_pool = [id for id in initial_unlabeled_pool if id not in selectedIDs]  

    # Initialize labeled pool
    cumulativeSentences = selectedSentences.copy()
    cumulativeLabels = selectedLabels.copy()

    # Train the model 
    y_pred, model = train_model(
        cumulativeSentences, 
        cumulativeLabels, 
        testSentences,
        testLabels,
        output_dir=f"/shared/25abk2/thesis/AL_models/entropy/{MODEL}_saved_models/",
    )

    # Evaluate the model
    accuracy = accuracy_score(testLabels, y_pred)
    f1_macro = f1_score(testLabels, y_pred, average='macro')
    f1_micro = f1_score(testLabels, y_pred, average='micro')
    print("Model accuracy after seed: ", accuracy)
    print("Model F1 macro after seed: ", f1_macro)
    
    print_confusion_matrix(testLabels, y_pred)
    
    # Log the evaluation metrics
    # log_accuracy(accuracy_log_file, f"Iteration 1: accuracy = {accuracy}")
    log_accuracy(f1macro_log_file, f"Iteration 1: F1 macro score = {f1_macro}")
    # log_accuracy(f1micro_log_file, f"Iteration 1: F1 micro score = {f1_micro}")

    return cumulativeLabels, cumulativeSentences, current_unlabeled_pool, model


def active_learning_loop(
    current_unlabeled_pool: List[str], 
    initial_unlabeled_pool: List[str], 
    cumulativeLabels: List[str], 
    cumulativeSentences: List[str], 
    model: RobertaForSequenceClassification, 
    df: pd.DataFrame, 
    text_column: str,
    label_column: str,
    accuracy_log_file: str,
    f1macro_log_file: str,
    f1micro_log_file: str,
    batch_size: int,
    annotation_budget: int,
    run_id: int,
    testSentences: List[str],
    testLabels: List[str],
) -> None:
    """
    Runs the active learning loop, selecting and labeling data in iterations.

    The process involves:
    - Selecting a batch of the most uncertain instances using entropy.
    - Updating the labeled pool with the new samples.
    - Retraining and evaluating the model after each selection.

    Args:
        current_unlabeled_pool (List[str]): List of unique identifiers for the current pool of unlabeled data.
        initial_unlabeled_pool (List[str]): List of unique identifiers in the original unlabeled pool.
        cumulative_labels (List[int]): List of labels for the labeled dataset.
        cumulative_sentences (List[str]): List of sentences in the labeled dataset.
        model (RobertaForSequenceClassification): Trained RoBERTa model used for classification.
        df (pd.DataFrame): Dataframe containing the dataset.
        text_column (str): Name of the column containing text data.
        label_column (str): Name of the column containing label data.
        accuracy_log_file (str): Path to log accuracy metrics.
        f1macro_log_file (str): Path to log F1 macro scores.
        f1micro_log_file (str): Path to log F1 micro scores.
        batch_size (int): Number of instances to label in each iteration.
        annotation_budget (int): Total number of instances that can be labeled.
        run_id (int): Unique identifier for the active learning run.
        test_sentences (List[str]): List of test sentences.
        test_labels (List[int]): List of test labels.

    Returns:
        None
    """
    iteration = 2
    while len(current_unlabeled_pool) > (len(initial_unlabeled_pool) - annotation_budget):
        iter_start_time = time.time()
        #print(f"Iteration {iteration} - Remaining unlabeled pool: {len(current_unlabeled_pool)}")

        # Vectorize the unlabeled pool for probability prediction
        unlabeled_pool_df = df[df['unique_id'].isin(current_unlabeled_pool)]

        # NEED TO BE VECTORIZED???

        # Predict probabilities of each classifier for each instance
        if (MODEL == "roberta"):
            tokenizer = RobertaTokenizerFast.from_pretrained(
                "roberta-large",
                padding_side=PADDING_SIDE,  # Pad sequences on the right
                truncation_side=TRUNCATION_SIDE,  # Truncate sequences on the right
            )
        elif (MODEL == "modern"):        
            tokenizer = AutoTokenizer.from_pretrained(
            "answerdotai/ModernBERT-base",
            padding_side=PADDING_SIDE,
            truncation_side=TRUNCATION_SIDE
            )
        else:
            print(f"incompatible model: {MODEL}")
            exit(1)
        
        entropy_time = time.time()
        print("starting predict proba")
        uniqueID_to_probabilities = predict_proba(model, tokenizer, unlabeled_pool_df, text_column)

        # Calculate the entropy of each instance
        print("starting calculate entropy")
        uniqueID_to_entropies = calculate_entropy(uniqueID_to_probabilities)
        entropy_elapsed_time = time.time() - entropy_time
        print(f"run {run_id} entropy calc completed in {entropy_elapsed_time:.2f} seconds.\n")
        
        
        # Select the BATCH_SIZE instances with the highest entropies
        selectedIDs = [
            uniqueID for uniqueID, _ in sorted(uniqueID_to_entropies.items(), key=lambda item: item[1], reverse=True)[:batch_size]
        ]       
        selected_df = df[df['unique_id'].isin(selectedIDs)]
        selectedSentences = selected_df[text_column].tolist() 
        selectedLabels = selected_df[label_column].tolist() 

        # Add the selected instances to the labeled pool
        cumulativeSentences.extend(selectedSentences)
        cumulativeLabels.extend(selectedLabels)
        #print(f"Iteration {iteration} - Current labeled pool: {len(cumulativeSentences)}")

        # Remove the selected instances from the unlabeled pool
        current_unlabeled_pool = [id for id in current_unlabeled_pool if id not in selectedIDs]
        
        # Move model back to GPU for further training (if available)
        if torch.cuda.is_available():
            model.to("cuda")

        # Train the model with the labeled pool
        y_pred, model = train_model(
            cumulativeSentences, 
            cumulativeLabels, 
            testSentences,
            testLabels,
            output_dir=f"/shared/25abk2/thesis/AL_models/entropy/{MODEL}_saved_models/",
        )
        
        # Evaluate the model
        accuracy = accuracy_score(testLabels, y_pred)
        f1_macro = f1_score(testLabels, y_pred, average='macro')
        f1_micro = f1_score(testLabels, y_pred, average='micro')
        print(f"Run {run_id} iteration {iteration} - model accuracy = {accuracy}, F1 macro score = {f1_macro}, F1 micro score = {f1_micro}")
        
        print_confusion_matrix(testLabels, y_pred)
        
        print("\nTrue Label Distribution in Current Labeled Pool:")
        train_label_counts = Counter(cumulativeLabels)
        for label, count in sorted(train_label_counts.items()):
            print(f"Label {label}: {count} instances")
        
        print("\nTrue Label Distribution in Test Set:")
        test_label_counts = Counter(testLabels)
        for label, count in sorted(test_label_counts.items()):
            print(f"Label {label}: {count} instances")

        print("\nPredicted Label Distribution on Test Data:")
        pred_test_label_counts = Counter(y_pred)
        for label, count in sorted(pred_test_label_counts.items()):
            print(f"Label {label}: {count} instances")
        
        # Log the evaluation metrics
        # log_accuracy(accuracy_log_file, f"Iteration {iteration}: accuracy = {accuracy}")
        log_accuracy(f1macro_log_file, f"Iteration {iteration}: F1 macro score = {f1_macro}")
        # log_accuracy(f1micro_log_file, f"Iteration {iteration}: F1 micro score = {f1_micro}")
        
        iter_elapsed_time = time.time() - iter_start_time
        print(f"run {run_id} iteration {iteration} completed in {iter_elapsed_time:.2f} seconds.\n")        
        
        iteration += 1

    print(f"Run {run_id} active learning loop complete.")


def main_workflow(run_id: int) -> None:
    """
    Runs the complete active learning pipeline, including dataset initialization, 
    seed labeling, and iterative learning.

    Steps:
    - Loads dataset configurations.
    - Splits data into training and testing sets.
    - Performs an initial round of labeling (seed labeling).
    - Runs the active learning loop for iterative improvements.

    Args:
        run_id (int): Unique identifier for the execution run.

    Returns:
        None
    """
    print(f"Starting run {run_id}")
    start_time = time.time()

    # Initialize dataset, directory, and log files
    dataset_name = DATASET_NAME
    config = dataset_config[dataset_name]
    current_dir = os.path.dirname(os.path.abspath(__file__))
    accuracy_log_file = initialize_log(current_dir, "entropy", "accuracy", dataset_name, run_id)
    f1macro_log_file = initialize_log(current_dir, f"entropy{RUN_TYPE}", "f1-macro", dataset_name, run_id)
    f1micro_log_file = initialize_log(current_dir, "entropy", "f1-micro", dataset_name, run_id)

    # Define test and train data
    train_filepath = TRAIN_FILEPATH
    test_filepath = TEST_FILEPATH
    train_dataframe = pd.read_csv(train_filepath)
    test_dataframe = pd.read_csv(test_filepath)
    trainIDs = train_dataframe["unique_id"].tolist()
    testIDs = test_dataframe["unique_id"].tolist()

    batch_size = BATCH_SIZE_FOMC
    annotation_budget = ANNOTATION_BUDGET_FOMC

    current_unlabeled_pool, initial_unlabeled_pool = trainIDs, trainIDs
    testSentences, testLabels = extract_test_data(test_dataframe, testIDs, config["text_column"], config["label_column"])

    # Perform seed labeling
    cumulativeLabels, cumulativeSentences, current_unlabeled_pool, model = seed_labeling(
        current_unlabeled_pool, 
        initial_unlabeled_pool, 
        testSentences,
        testLabels,
        train_dataframe,
        config["text_column"],
        config["label_column"],
        accuracy_log_file,
        f1macro_log_file,
        f1micro_log_file,
        batch_size
    )

    # Begin active learning loop
    active_learning_loop(
        current_unlabeled_pool,
        initial_unlabeled_pool,
        cumulativeLabels,
        cumulativeSentences,
        model,
        train_dataframe,
        config["text_column"],
        config["label_column"],
        accuracy_log_file,
        f1macro_log_file,
        f1micro_log_file,
        batch_size,
        annotation_budget,
        run_id,
        testSentences,
        testLabels
    )

    print(f"Run {run_id} completed in {time.time() - start_time:.2f} seconds.")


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
        "RUN_TYPE": RUN_TYPE,
        "MODEL": MODEL,
        "DATASET_NAME": DATASET_NAME,
        "TRAIN_FILEPATH": TRAIN_FILEPATH,
        "TEST_FILEPATH": TEST_FILEPATH,
        "BATCH_SIZE_FOMC": BATCH_SIZE_FOMC,
        "ANNOTATION_BUDGET_FOMC": ANNOTATION_BUDGET_FOMC,
        "LIMITED": LIMITED,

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
    
    if LIMITED == True:
        ANNOTATION_BUDGET_FOMC = 150

    num_runs = 5
    for run_id in range(1, num_runs + 1):
        main_workflow(run_id)