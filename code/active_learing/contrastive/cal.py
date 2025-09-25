"""
Developer: Alisa Kanganis 

This script runs the CAL algorithm for the active learning loop 
"""

from typing import List, Tuple, Dict
import pandas as pd
import torch
import torch.nn.functional as F
import math
import sys
import os
import scipy.stats
from concurrent.futures import ProcessPoolExecutor
import time
from torch.utils.data import DataLoader
from transformers import (
    RobertaTokenizerFast, RobertaForSequenceClassification, Trainer, TrainingArguments, RobertaTokenizerFast, 
    AutoConfig, AutoTokenizer, ModernBertForSequenceClassification, ModernBertConfig
)
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, confusion_matrix
from scipy.spatial.distance import euclidean
from scipy.stats import entropy
import numpy as np
from torch.optim import AdamW
import yaml
from datetime import datetime
import logging
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import KNeighborsClassifier
from torch import nn
from collections import Counter


# RobertaForSequenceClassification implicitly extracts CLS token 
# Final logits correspond to CLS token
# https://github.com/huggingface/transformers/blob/3ee431dd4c720e67e35a449b453d3dc2b15ccfff/src/transformers/modeling_roberta.py#L539

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from utils import initialize_log, log_accuracy, random_query, extract_test_data


RUN_TYPE = "_blah" # "_75-25"
MODEL = "roberta"
DATASET_NAME = "stance"  # "mnli" or "fomc" or "stance"
# TRAIN_FILEPATH = "/shared/25abk2/thesis/stance_data/augmented_vast_train.csv"
# TEST_FILEPATH = "/shared/25abk2/thesis/stance_data/augmented_vast_test.csv"
TRAIN_FILEPATH = "/shared/25abk2/thesis/stance_data/augmented_25-75_vast_train.csv"
TEST_FILEPATH = "/shared/25abk2/thesis/stance_data/augmented_25-75_vast_test.csv"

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
EARLY_STOPPING_PATIENCE= None

# For tokenizer
PADDING_SIDE = "right"
TRUNCATION_SIDE = "right"
PADDING = "max_length"
TRUNCATION = "only_first"
MAX_LENGTH = 512

# For Querying Strategy
DISTANCE = "cosine"
BATCH_SIZE_INFERENCE = 100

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

SENT1 = "Yes, that would be better, I think."
SENT2 = " If we can't communicate how we intend to implement effectively, then we ought to have second thoughts about the goals that we're setting."
SENT3 = "That's probably the way to do it."

def new_new_contrastive_query(
    current_unlabeled_pool: List[str], 
    cumulativeSentences: List[str],  
    model: RobertaForSequenceClassification,  
    k: int,  
    batch_size: int,  
    id_to_text: Dict[str, str]  
) -> List[str]:
    """
    Selects a batch of informative unlabeled instances using contrastive sampling. 
    This is done by computing the KL divergence between an unlabeled candidate's 
    predicted probability distribution and those of its k-nearest labeled neighbors 
    (using [CLS] embeddings for similarity search).

    Args:
        current_unlabeled_pool (List[str]): List of unique IDs representing the unlabeled pool.
        cumulativeSentences (List[str]): List of sentences corresponding to already labeled data.
        model (RobertaForSequenceClassification): Trained RoBERTa model used for extracting embeddings and probabilities.
        k (int): Number of nearest neighbors to retrieve for KL divergence computation.
        batch_size (int): Number of most uncertain instances to select.
        id_to_text (Dict[str, str]): Mapping of unique ID to text for unlabeled instances.

    Returns:
        List[str]: List of unique IDs corresponding to the most uncertain selected instances.
    """
    print(f"\n=== Starting Contrastive Query ===")
    print(f"Total labeled samples: {len(cumulativeSentences)}")
    print(f"Total unlabeled candidates: {len(current_unlabeled_pool)}")
    
    query_start_time = time.time()
    model.to(device).eval()
        
    if (MODEL == "roberta"):
        # Load the tokenizer and model
        tokenizer = RobertaTokenizerFast.from_pretrained(
            "roberta-large",
            padding_side=PADDING_SIDE,  # Pad sequences on the right
            truncation_side=TRUNCATION_SIDE,  # Truncate sequences on the right
        )
    elif (MODEL == "modern"):
        # Load the tokenizer and model
        tokenizer = AutoTokenizer.from_pretrained(
            "answerdotai/ModernBERT-base",
            padding_side=PADDING_SIDE,
            truncation_side=TRUNCATION_SIDE
        )
    else:
        print(f"incompatible model: {MODEL}")
        exit(1)
    
    labeled_tokens = tokenizer(cumulativeSentences, return_tensors="pt", padding=PADDING, truncation=True, max_length=MAX_LENGTH).to(device)

    # 1. Extract labeled representations & probabilities
    with torch.no_grad(): # Use no_grad for feature extraction (gradients not needed)
        if (MODEL == "roberta"):
            model_output = model.roberta(**labeled_tokens)
            labeled_repr = model_output.last_hidden_state[:, 0,:].detach().cpu().numpy() 
        elif (MODEL == "modern"):
            model_output = model(**labeled_tokens, output_hidden_states=True)
            last_hidden_state = model_output.hidden_states[-1]  # Last layer's hidden state
            labeled_repr = last_hidden_state[:, 0, :].detach().cpu().numpy()  # CLS token
        else:
            print(f"incompatible model: {MODEL}")
            exit(1)
        # # (num_labeled, hidden_size)
        labeled_logits = model(**labeled_tokens).logits
        labeled_probs = F.softmax(labeled_logits, dim=-1).cpu().tolist()  # (num_labeled, num_classes)
    
    # print(f"Extracted {len(labeled_repr)} labeled embeddings with shape {labeled_repr.shape}")
    
    # 2. Train KNN on labeled representations
    num_labeled_samples = len(labeled_repr)
    adjusted_k = min(k, num_labeled_samples) # ensure k does not exceed number of labeled samples in early iterations
    
    neigh = KNeighborsClassifier(n_neighbors=adjusted_k, metric="cosine")
    neigh.fit(X=labeled_repr, y=np.arange(len(labeled_repr)))
    criterion = nn.KLDivLoss(reduction="none")
    
    # # TESTING: TRACKING TEXTS AND NEAREST NEIGHBORS OVER TRAINING PROCESS
    # tracked_sentences = [SENT1, SENT2, SENT3]
    # tracked_tokens = tokenizer(tracked_sentences, return_tensors="pt", padding=PADDING, truncation=True, max_length=MAX_LENGTH).to(device)
    # with torch.no_grad():
    #     if (MODEL == "roberta"):
    #         model_output = model.roberta(**labeled_tokens)
    #         tracked_repr = model_output.last_hidden_state[:, 0, :].detach().cpu().numpy()  # (3, hidden_size)
    #     elif (MODEL == "modern"):
    #         model_output = model(**labeled_tokens)
    #         last_hidden_state = model_output.hidden_states[-1]  # Last layer's hidden state
    #         tracked_repr = last_hidden_state[:, 0, :].detach().cpu().numpy()  # CLS token
    #     else:
    #         print(f"incompatible model: {MODEL}")
    #         exit(1)
    # tracked_distances, tracked_neighbors = neigh.kneighbors(tracked_repr, return_distance=True)  # (3, k)
    # print("\nTracking Evolution of Nearest Neighbors:")
    # for i, sent in enumerate(tracked_sentences):
    #     print(f"\nSentence {i+1}: {sent}")
    #     for j in range(min(3, k)):  # Print top 3 neighbors
    #         neighbor_text = cumulativeSentences[tracked_neighbors[i, j]]
    #         print(f"  Neighbor {j+1}: {neighbor_text} (Distance: {tracked_distances[i, j]:.4f})")

    # 3. Extract embeddings for all unlabeled candidates
    unlabeled_texts = [id_to_text.get(uniqueID, None) for uniqueID in current_unlabeled_pool]
    unlabeled_repr_list = []
    unlabeled_log_probs_list = []
    
    for i in range(0, len(unlabeled_texts), BATCH_SIZE_INFERENCE):
        batch_texts = unlabeled_texts[i: i + BATCH_SIZE_INFERENCE]
        batch_tokens = tokenizer(batch_texts, return_tensors="pt", padding=PADDING, truncation=True, max_length=MAX_LENGTH).to(device) 

        with torch.no_grad():
            if (MODEL == "roberta"):
                model_output = model.roberta(**batch_tokens)
                batch_repr = model_output.last_hidden_state[:, 0, :].detach().cpu().numpy() # (num_labeled, hidden_size)
            elif (MODEL == "modern"):
                model_output = model(**batch_tokens, output_hidden_states=True)
                last_hidden_state = model_output.hidden_states[-1]  # Last layer's hidden state
                batch_repr = last_hidden_state[:, 0, :].detach().cpu().numpy()  # CLS token
            else:
                print(f"incompatible model: {MODEL}")
                exit(1)
            batch_logits = model(**batch_tokens).logits
            
            print(f"Shape of batch_logits (ModernBERT): {batch_logits.shape}")
            print(f"Shape of batch_logits (RoBERTa): {batch_logits.shape}")
            
            batch_log_probs = F.log_softmax(batch_logits, dim=-1).cpu().numpy()  # (num_unlabeled, num_classes)

        unlabeled_repr_list.append(batch_repr)
        unlabeled_log_probs_list.append(batch_log_probs)

    # Convert lists to numpy arrays
    unlabeled_repr = np.vstack(unlabeled_repr_list)
    unlabeled_log_probs = np.vstack(unlabeled_log_probs_list)

    print(f"Extracted {len(unlabeled_repr)} unlabeled embeddings with shape {unlabeled_repr.shape}")

    # 4. Find k-nearest neighbors for all unlabeled candidates
    print(f"\nFinding k-nearest neighbors for all unlabeled candidates...")
    distances, neighbors = neigh.kneighbors(unlabeled_repr, return_distance=True)  # (num_unlabeled, k)

    print(f"Example distances for first sample: {distances[:1]}")

    # Retrieve probability distributions of k-nearest neighbors
    labeled_probs = np.array(labeled_probs)
    neighbors = np.array(neighbors)
    probs_neighbors = labeled_probs[neighbors]  # (num_unlabeled, k, num_classes)
    # probs_neighbors = np.take_along_axis(labeled_probs, neighbors[..., None], axis=0)

    # print(f"MODEL: {MODEL}")
    # print(f"Shape of labeled_repr: {labeled_repr.shape}")
    # print(f"Shape of unlabeled_repr: {unlabeled_repr.shape}")
    # print(f"Shape of labeled_probs: {labeled_probs.shape}")
    # print(f"Shape of unlabeled_log_probs: {unlabeled_log_probs.shape}")
    # print(f"Shape of neighbors: {neighbors.shape}")
    # print(f"Shape of probs_neighbors: {probs_neighbors.shape}")

    # 5. Compute KL divergence
    # print(f"\nComputing KL divergence scores...")
    unlabeled_log_probs_expanded = np.expand_dims(unlabeled_log_probs, axis=1)  # (num_unlabeled, 1, num_classes), expand because probs_neighbors.shape is (num_unlabeled, k, num_classes)
    kl_scores = criterion(torch.tensor(unlabeled_log_probs_expanded), torch.tensor(probs_neighbors)).sum(dim=-1).cpu().numpy() # (num_unlabeled, k)
    
    # Compute mean KL divergence per unlabeled sample
    final_kl_scores = np.mean(kl_scores, axis=1)  # (num_unlabeled)

    # print(f"Example KL scores for first 20 samples: {final_kl_scores[:20]}")

    # 6. Select batch_size most uncertain samples (highest KL divergences)
    sorted_kl_scores = np.sort(final_kl_scores)[::-1]  # Sort in descending order
    print(f"Top KL Scores: {sorted_kl_scores[:15]}") 

    # print(f"\nSelecting top {batch_size} most uncertain samples...")
    selected_indices = np.argsort(final_kl_scores)[-batch_size:][::-1]
    selectedIDs = [current_unlabeled_pool[i] for i in selected_indices]
    
    # # Print examples of candidate texts and their three nearest neighbors
    # print("\nExample Selected Candidates and Nearest Neighbors")
    # for i in range(min(3, len(selectedIDs))): 
    #     candidate_text = id_to_text[selectedIDs[i]]
    #     nearest_neighbor_texts = [id_to_text[current_unlabeled_pool[neighbors[selected_indices[i], j]]] for j in range(min(3, k))]

    #     print(f"\nCandidate {i+1}: {candidate_text}")
    #     for j, neighbor_text in enumerate(nearest_neighbor_texts):
    #         print(f"  Neighbor {j+1}: {neighbor_text}")

    # 7. Summary
    print(f"Selected IDs (top KL scores): {selectedIDs[:5]}")
    print(f"=== Contrastive Query Completed in {time.time() - query_start_time:.2f} seconds ===\n")

    return selectedIDs


def compute_metrics(eval_pred):
    """
    Computes evaluation metrics (accuracy) for the model's predictions.

    Parameters:
        eval_pred (tuple): A tuple containing logits (model predictions) and true labels.

    Returns:
        dict: A dictionary containing the accuracy score.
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


def train_model(
    labeledSentences: List[str],  
    trainLabels: List[int],  
    testSentences: List[str],  
    testLabels: List[str],
    output_dir: str = "/shared/25abk2/thesis/AL_models/contrastive/roberta_saved_models/"  
) -> Tuple[List[int], RobertaForSequenceClassification]:  
    """
    Trains a RoBERTa model on labeled data and evaluates it on a test set.

    The function tokenizes the provided training and test sentences, fine-tunes a RoBERTa 
    model for classification, evaluates its performance, and returns the predicted labels 
    on the test set along with the trained model.

    Args:
        labeledSentences (List[str]): Sentences to be used for training.
        trainLabels (List[int]): Corresponding class labels for training sentences.
        testSentences (List[str]): Sentences to be used for evaluation.
        output_dir (str, optional): Directory to save the trained model. Defaults to the specified path.

    Returns:
        Tuple[List[int], RobertaForSequenceClassification]: 
            - List of predicted labels for the test set.
            - The trained RoBERTa model.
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
    # test_dataset = Dataset.from_dict({"text": testSentences, "label": testLabels})
    
    # print("Datasets converted to Hugging Face")

    def tokenize(batch):
        return tokenizer(batch['text'], padding=PADDING, truncation=TRUNCATION, max_length=MAX_LENGTH)

    train_dataset = train_dataset.map(tokenize, batched=True)
    test_dataset = test_dataset.map(tokenize, batched=True)
    
    # print("Datasets tokenized")
    
    os.environ["TOKENIZERS_PARALLELISM"] = "false"  # Prevent tokenizer deadlocks
    
    # Define training arguments    
    training_args = TrainingArguments(
        # dataloader_num_workers=0,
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
        compute_metrics=compute_metrics,
        optimizers=(optimizer, None),
        # callbacks=[EarlyStoppingCallback(early_stopping_patience=EARLY_STOPPING_PATIENCE)]  
    )
    
    # Train the model
    # print("Training model...")
    trainer.train()

    # # Save the model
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
        
    print("Predictions made...")

    return predictions, model


def seed_labeling(
    current_unlabeled_pool: List[str],  
    initial_unlabeled_pool: List[str],  
    testSentences: List[str],  
    testLabels: List[int],  
    df: pd.DataFrame,  
    text_column: str,  
    label_column: str,  
    accuracy_log_file: str,  
    f1macro_log_file: str,  
    f1micro_log_file: str,  
    batch_size: int,
    run_id: int
) -> Tuple[List[str], List[str], List[str], RobertaForSequenceClassification]:  
    """
    Performs seed labeling by selecting an initial batch of data points, training a model, 
    and evaluating its performance.

    This function selects batch_size instances from the unlabeled pool, trains a RoBERTa model 
    on the labeled data, evaluates it on a test set, and logs accuracy and F1 scores.

    Args:
        current_unlabeled_pool (List[str]): List of unique IDs representing the current unlabeled pool.
        initial_unlabeled_pool (List[str]): List of unique IDs in the original unlabeled pool.
        testSentences (List[str]): List of test set sentences.
        testLabels (List[int]): Corresponding labels for the test set.
        df (pd.DataFrame): DataFrame containing the dataset.
        text_column (str): Name of the column containing the text data in df.
        label_column (str): Name of the column containing label data in df.
        accuracy_log_file (str): Path to the file where accuracy metrics are logged.
        f1macro_log_file (str): Path to the file where F1 macro scores are logged.
        f1micro_log_file (str): Path to the file where F1 micro scores are logged.
        batch_size (int): Number of samples to select for initial labeling.

    Returns:
        Tuple:
            - List[str]: Labels assigned to the selected instances.
            - List[str]: Sentences corresponding to the labeled instances.
            - List[str]: Updated pool of unlabeled instances after selection.
            - RobertaForSequenceClassification: Trained RoBERTa model.
    """
    print("Labeling seed batch...")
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
        output_dir=f"/shared/25abk2/thesis/AL_models/contrastive/{MODEL}_saved_models/run_{run_id}",
    )

    # Evaluate the model
    accuracy = accuracy_score(testLabels, y_pred)
    f1_macro = f1_score(testLabels, y_pred, average='macro')
    # f1_micro = f1_score(testLabels, y_pred, average='micro')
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
    cumulativeLabels: List[int],  
    cumulativeSentences: List[str],  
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
    testLabels: List[int],  
    model: RobertaForSequenceClassification,  
    k: int = 100  
) -> None:  
    """
    Executes the active learning loop by iteratively selecting and labeling data, training the model, 
    and updating the labeled pool.

    The function selects new data points for labeling using a contrastive sampling strategy, retrains 
    the RoBERTa model with updated labeled data, evaluates its performance, and logs accuracy and F1 scores.

    Args:
        current_unlabeled_pool (List[str]): List of unique IDs representing the current unlabeled pool.
        initial_unlabeled_pool (List[str]): List of unique IDs in the original unlabeled pool.
        cumulativeLabels (List[int]): List of labels assigned to the labeled dataset.
        cumulativeSentences (List[str]): List of sentences corresponding to the labeled dataset.
        df (pd.DataFrame): DataFrame containing the dataset.
        text_column (str): Name of the column containing text data in df.
        label_column (str): Name of the column containing label data in df.
        accuracy_log_file (str): Path to the file where accuracy metrics are logged.
        f1macro_log_file (str): Path to the file where F1 macro scores are logged.
        f1micro_log_file (str): Path to the file where F1 micro scores are logged.
        batch_size (int): Number of samples to select in each iteration.
        annotation_budget (int): Maximum number of instances that can be labeled.
        run_id (int): Unique identifier for the current active learning run.
        testSentences (List[str]): List of test set sentences.
        testLabels (List[int]): Corresponding labels for the test set.
        model (RobertaForSequenceClassification): The current RoBERTa model being trained.
        k (int, optional): Number of nearest neighbors to use in contrastive sampling. Default is 100.

    Returns:
        None
    """
    all_train_sentences = df[text_column].to_list()
    all_train_labels = df[label_column].to_list()

    # Begin active learning loop
    iteration = 2
    while len(current_unlabeled_pool) > (len(initial_unlabeled_pool) - annotation_budget):
        iter_start_time = time.time()
        #print(f"Iteration {iteration} - Remaining unlabeled pool: {len(current_unlabeled_pool)}")

        # Get the sentences of the current unlabeled pool
        id_to_text = {row['unique_id']: row[text_column] for _, row in df.iterrows() if row['unique_id'] in current_unlabeled_pool}

        # Get the next BATCH_SIZE sentences to 'label' based on unseen n-gram weights
        selectedIDs = new_new_contrastive_query(current_unlabeled_pool, cumulativeSentences, model, k, batch_size, id_to_text)
        print("IDs selected from contrastive query...")
        
        # Remove the selected instances from the unlabeled pool
        current_unlabeled_pool = [id for id in current_unlabeled_pool if id not in selectedIDs]
        
        # Get the selected sentences and labels
        selected_df = df[df['unique_id'].isin(selectedIDs)]
        selectedSentences = selected_df[text_column].to_list()
        selectedLabels = selected_df[label_column].to_list()

        # Add the selected instances to the labeled pool
        cumulativeSentences.extend(selectedSentences)
        cumulativeLabels.extend(selectedLabels)
        #print(f"Iteration {iteration} - Current labeled pool: {len(cumulativeSentences)}")       

        # Train the model with the labeled pool, evaluate on the test set
        y_pred_test, model = train_model(
            cumulativeSentences, 
            cumulativeLabels, 
            testSentences,
            testLabels,
            output_dir=f"/shared/25abk2/thesis/AL_models/contrastive/{MODEL}_saved_models/run_{run_id}",
        )
        
        # Evaluate the model
        test_accuracy = accuracy_score(testLabels, y_pred_test)
        test_f1_macro = f1_score(testLabels, y_pred_test, average='macro')
        
        # Compute Confusion Matrix
        print_confusion_matrix(testLabels, y_pred_test)
        
        print(f"\nActive Learning run {run_id} iteration {iteration} - Test Set Metrics")
        print(f"Accuracy: {test_accuracy:.4f}")
        print(f"F1: {test_f1_macro:.4f}")

        # Log the evaluation metrics
        # log_accuracy(accuracy_log_file, f"Iteration {iteration}: accuracy = {test_accuracy}")
        log_accuracy(f1macro_log_file, f"Iteration {iteration}: F1 macro score = {test_f1_macro}")
        
        # # Train the model with the labeled pool, evaluate on the train set
        # y_pred_train, model_on_training = train_model(
        #     cumulativeSentences, 
        #     cumulativeLabels, 
        #     all_train_sentences,
        #     output_dir=f"/shared/25abk2/thesis/AL_models/contrastive/roberta_saved_models/run_{run_id}",
        # )
        
        # # Evaluate the model
        # train_accuracy = accuracy_score(all_train_labels, y_pred_train)
        # train_f1_macro = f1_score(all_train_labels, y_pred_train, average='macro')
        
        # print(f"\\nActive Learning run {run_id} iteration {iteration} - Entire Train Set Metrics")
        # print(f"Accuracy: {train_accuracy:.4f}")
        # print(f"F1: {train_f1_macro:.4f}")
        
        # # Train the model with the labeled pool, evaluate on the labeled pool? 
        # y_pred_labeled, model_on_lab_pool = train_model(
        #     cumulativeSentences, 
        #     cumulativeLabels, 
        #     cumulativeSentences,
        #     output_dir=f"/shared/25abk2/thesis/AL_models/contrastive/roberta_saved_models/run_{run_id}",
        # )
        
        # # Evaluate the model
        # labeled_accuracy = accuracy_score(cumulativeLabels, y_pred_labeled)
        # labeled_f1_macro = f1_score(cumulativeLabels, y_pred_labeled, average='macro')
        
        # print(f"\\nActive Learning run {run_id} iteration {iteration} - Labeled Pool Metrics")
        # print(f"Accuracy: {labeled_accuracy:.4f}")
        # print(f"F1: {labeled_f1_macro:.4f}")

        print("\nTrue Label Distribution in Current Labeled Pool:")
        train_label_counts = Counter(cumulativeLabels)
        for label, count in sorted(train_label_counts.items()):
            print(f"Label {label}: {count} instances")
            
        # print("\nPredicted Label Distribution on Current Labeled Pool:")
        # pred_train_label_counts = Counter(y_pred_labeled)
        # for label, count in sorted(pred_train_label_counts.items()):
        #     print(f"Label {label}: {count} instances")

        print("\nLabel Distribution in Entire Test Set:")
        test_label_counts = Counter(testLabels)
        for label, count in sorted(test_label_counts.items()):
            print(f"Label {label}: {count} instances")

        print("\nPredicted Label Distribution on Test Data:")
        pred_test_label_counts = Counter(y_pred_test)
        for label, count in sorted(pred_test_label_counts.items()):
            print(f"Label {label}: {count} instances")

        iter_elapsed_time = time.time() - iter_start_time
        print(f"run {run_id} iteration {iteration} completed in {iter_elapsed_time:.2f} seconds.\n")

        iteration += 1

    print(f"Run {run_id} active learning loop complete.")


def main_workflow(run_id: int) -> None:
    """
    Executes the main workflow of the active learning pipeline.

    This function initializes the dataset configuration, sets up logging, 
    performs an initial round of seed labeling, and executes the active learning loop.

    Args:
        run_id (int): Unique identifier for the current execution run, 
                      used to differentiate multiple runs.

    Returns:
        None
    """
    print(f"Starting run {run_id}")
    start_time = time.time()

    # Initialize dataset, directory, and log files
    dataset_name = DATASET_NAME
    config = dataset_config[dataset_name]
    current_dir = os.path.dirname(os.path.abspath(__file__))
    accuracy_log_file = initialize_log(current_dir, "contrastive", "accuracy", dataset_name, run_id)
    f1macro_log_file = initialize_log(current_dir, f"contrastive{RUN_TYPE}", "f1-macro", dataset_name, run_id)
    f1micro_log_file = initialize_log(current_dir, "contrastive", "f1-micro", dataset_name, run_id)

    # # Define test and train data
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
        batch_size,
        run_id
    )

    # Begin active learning loop
    active_learning_loop(
        current_unlabeled_pool,
        initial_unlabeled_pool,
        cumulativeLabels,
        cumulativeSentences,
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
        testLabels,
        model
    )

    print(f"Run {run_id} completed in {time.time() - start_time:.2f} seconds.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    from transformers import logging as hf_logging
    hf_logging.set_verbosity_debug()
    hf_logging.enable_default_handler()
    hf_logging.enable_explicit_format()
    
    save_folder = "/shared/25abk2/thesis/AL_models/contrastive/contrastive_configs/"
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
        "MAX_LENGTH": MAX_LENGTH,
        
        # For querying strategy
        "DISTANCE": DISTANCE,
        "BATCH_SIZE_INFERENCE": BATCH_SIZE_INFERENCE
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