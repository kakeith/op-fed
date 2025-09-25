"""
Developer: Alisa Kanganis 

This script runs the ngram baseline for the active learning loop 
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
import yaml
from datetime import datetime
from collections import Counter


sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from utils import initialize_log, log_accuracy, random_query, extract_test_data

RUN_TYPE = "fomc" # "_75-25"
MODEL = "roberta"
DATASET_NAME = "fomc"  # "mnli" or "fomc" or "stance"
TRAIN_FILEPATH = "/shared/25abk2/thesis/simulation_fomc_TDW/augmented_TDW_train_binary.csv"
TEST_FILEPATH = "/shared/25abk2/thesis/simulation_fomc_TDW/augmented_TDW_test_binary.csv"
# TRAIN_FILEPATH = "/shared/25abk2/thesis/stance_data/augmented_vast_train.csv"
# TEST_FILEPATH = "/shared/25abk2/thesis/stance_data/augmented_vast_test.csv"
# TRAIN_FILEPATH = "/shared/25abk2/thesis/stance_data/augmented_25-75_vast_train.csv"
# TEST_FILEPATH = "/shared/25abk2/thesis/stance_data/augmented_25-75_vast_test.csv"

BATCH_SIZE_FOMC = 50
ANNOTATION_BUDGET_FOMC = 1000
MAX_NGRAM = 4
LIMITED = False

print("RUN_TYPE: ", RUN_TYPE)
print("MODEL: ", MODEL)
print("DATASET_NAME: ", DATASET_NAME)
print("TRAIN_FILEPATH: ", TRAIN_FILEPATH)
print("TEST_FILEPATH: ", TEST_FILEPATH)
print("BATCH_SIZE: ", BATCH_SIZE_FOMC)
print("ANNOTATION_BUDGET: ", ANNOTATION_BUDGET_FOMC)
print("MAX_NGRAM: ", MAX_NGRAM)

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


def generate_ngrams(file_path: str, N: int, text_column: str) -> Dict[int, List[Tuple[str]]]:
    """
    Generates n-grams for text data in a specified column of a CSV file.

    Args:
        file_path (str): Path to the input CSV file.
        N (int): Maximum n-gram size (e.g., 1 for unigrams, 2 for bigrams).
        text_column (str): Name of the column containing the text.

    Returns:
        Dict[int, List[Tuple[str]]]: A dictionary mapping unique IDs to lists of n-grams.
    """
    df = pd.read_csv(file_path, dtype={text_column: str})
    id_to_ngrams = {}

    for _, row in df.iterrows():
        unique_id = row['unique_id']
        text = row[text_column]
        # print(str(unique_id) + ": " + text)
        
        # Tokenize the text
        tokens = re.split(r'\W+', text.lower())
        tokens = [token for token in tokens if token]  # Remove empty strings
        
        # Generate n-grams
        n_grams = []
        for n in range(1, N + 1):
            n_grams.extend([
                tuple(tokens[i:i + n]) 
                for i in range(len(tokens) - n + 1)
            ])
        
        # Add to dictionary
        id_to_ngrams[unique_id] = n_grams
    
    return id_to_ngrams


def tokenize_text(text: str) -> List[str]:
    """
    Tokenizes the input text by splitting on any non-alphanumeric character.
    
    Args:
        text (str): The input text to tokenize.
        
    Returns:
        List[str]: A list of tokens, converted to lowercase and excluding any empty strings.
    """
    tokens = re.split(r'\W+', text.lower())
    return [token for token in tokens if token] # Remove empty strings


def sentence_weights(
    sentences: Dict[int, str],
    id_to_ngrams: Dict[int, List[Tuple[str]]],
    seen_ngrams: Set[Tuple[str]],
    batch_size: int,
    I: int = 1
) -> Tuple[Dict[int, float], List[int]]:
    """
    Calculates weights for each sentence using id_to_ngrams and selects the sentences
    with the highest weight iteratively.

    Args:
        sentences (Dict[int, str]): Dictionary of {uniqueID: sentence}.
        id_to_ngrams (Dict[int, List[Tuple[str]]]): Dictionary of precomputed n-grams for all sentences.
        seen_ngrams (Set[Tuple[str]]): Set of all n-grams from already selected sentences.
        batch_size (int): Number of sentences to select in the batch.
        I (int): Exponent factor for sentence length in weight calculation (default is 1).

    Returns:
        Tuple[Dict[int, float], List[int], Set[Tuple[str]]]:
            - A dictionary with each uniqueID as a key and its weight as the value, sorted in descending order of weight.
            - A flat list of uniqueIDs of the selected sentences.
            - A set of seen n-grams updated with the selected highest-weighted sentence
    """
    final_dict = {}
    selected_ids = []

    # Continue until all sentences have been exhausted or the batch size has been reached
    while len(final_dict) < len(sentences) and len(final_dict) < batch_size:
        temp_dict = {} # Stores {unqiueID: weights} for a single iteration

        # For each sentence in the unlabeled pool
        for unique_id, sent in sentences.items():

            # If the sentence has not already been selected
            if unique_id not in final_dict:

                # Count unseen n-grams 
                sent_ngrams = id_to_ngrams[unique_id]
                unseen_ngrams = sum(1 for ngram in sent_ngrams if ngram not in seen_ngrams)

                # Calculate weight
                weight = unseen_ngrams / (len(sent.split()) ** I)
                temp_dict[unique_id] = [weight, sent_ngrams]

        # Find the sentence with the highest weight in the unlabeled pool
        highest_weight_id = max(temp_dict, key=lambda k: temp_dict[k][0])
        highest_weight_value = temp_dict[highest_weight_id][0]
        highest_weight_ngrams = temp_dict[highest_weight_id][1]

        # Add the highest-weighted sentence to the final dictionary
        final_dict[highest_weight_id] = highest_weight_value

        # Add the n-grams from the highest-weighted sentence to the seen n-grams
        seen_ngrams.update(highest_weight_ngrams)  
        selected_ids.append(highest_weight_id)

    # Sort the final dictionary by weight in descending order
    final_dict = dict(sorted(final_dict.items(), key=lambda item: item[1], reverse=True))
    return final_dict, selected_ids, seen_ngrams


def my_compute_metrics(eval_pred: Tuple[torch.Tensor, torch.Tensor]) -> Dict[str, float]:
    """
    Computes classification evaluation metrics including accuracy, recall, precision, and F1-score.

    Args:
        eval_pred (Tuple[torch.Tensor, torch.Tensor]): A tuple containing model logits and true labels.

    Returns:
        Dict[str, float]: Dictionary containing evaluation metrics (accuracy, recall, precision, and F1 score).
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
    output_dir: str = "/shared/25abk2/thesis/AL_models/ngram/roberta_saved_models/",
) -> List[int]:
    """
    Trains a RoBERTa model on labeled text data and evaluates it on a test set.

    Args:
        labeledSentences (List[str]): List of sentences used for training.
        trainLabels (List[int]): Corresponding labels for the training sentences.
        testSentences (List[str]): List of sentences used for evaluation.
        output_dir (str): Directory where the trained model will be saved.

    Returns:
        List[int]: Predicted labels for the test set.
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
        logging_dir=f"{output_dir}/roberta_logs",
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

    # # Save the model
    # model.save_pretrained(output_dir)
    # tokenizer.save_pretrained(output_dir)
    # print(f"Model saved to {output_dir}")

    # Get label predictions
    model.eval()
    predictions = []
    for sentence in testSentences:
        inputs = tokenizer(sentence, return_tensors="pt", truncation=True, padding="max_length", max_length=512).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            pred_label = torch.argmax(outputs.logits, dim=-1).cpu().item()
        predictions.append(pred_label)

    return predictions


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
) -> Tuple[List[str], List[str], List[str]]:
    """
    Performs the seed labeling process, initializing the labeled pool with the first batch of data 
    and training the initial model.

    Args:
        current_unlabeled_pool (List[str]): List of unique IDs for the current unlabeled data pool.
        initial_unlabeled_pool (List[str]): List of unique IDs for the original unlabeled data pool.
        testSentences (List[str]): List of test set sentences.
        testLabels (List[str]): List of labels corresponding to the test set sentences.
        df (pd.DataFrame): DataFrame containing the dataset.
        text_column (str): Name of the column containing text data in the DataFrame.
        label_column (str): Name of the column containing label data in the DataFrame.
        accuracy_log_file (str): Path to the file for logging accuracy.
        f1macro_log_file (str): Path to the file for logging F1 macro scores.
        f1micro_log_file (str): Path to the file for logging F1 micro scores.
        batch_size (int): Number of samples to select in the seed batch.

    Returns:
        Tuple[List[str], List[str], List[str]]:
            - cumulativeLabels: List of all labeled data labels.
            - cumulativeSentences: List of all labeled data sentences.
            - current_unlabeled_pool: Updated list of unique IDs for the unlabeled data pool.
    """
    # Perform seed labeling
    selectedIDs, selectedSentences, selectedLabels = random_query(current_unlabeled_pool, batch_size, df, text_column, label_column)

    # Remove selected IDs from unlabeled pool
    current_unlabeled_pool = [id for id in initial_unlabeled_pool if id not in selectedIDs]  

    # Initialize labeled pool
    cumulativeSentences = selectedSentences.copy()
    cumulativeLabels = selectedLabels.copy()

    # Train the model 
    y_pred = train_model(
        cumulativeSentences, 
        cumulativeLabels, 
        testSentences,
        testLabels,
        output_dir=f"/shared/25abk2/thesis/AL_models/ngram/{MODEL}_saved_models/",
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

    return cumulativeLabels, cumulativeSentences, current_unlabeled_pool


def active_learning_loop(
    current_unlabeled_pool: List[str],
    initial_unlabeled_pool: List[str],
    cumulativeLabels: List[str],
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
    testLabels: List[str],
    id_to_ngrams: Dict[int, List[Tuple[str]]]
) -> None:
    """
    Executes the active learning loop, iteratively selecting and labeling data, training the model,
    and updating the labeled pool.

    Args:
        current_unlabeled_pool (List[str]): List of unique IDs for the current unlabeled data pool.
        initial_unlabeled_pool (List[str]): List of unique IDs for the original unlabeled data pool.
        cumulativeLabels (List[str]): List of all labeled data labels.
        cumulativeSentences (List[str]): List of all labeled data sentences.
        df (pd.DataFrame): DataFrame containing the dataset.
        text_column (str): Name of the column containing text data in the DataFrame.
        label_column (str): Name of the column containing label data in the DataFrame.
        accuracy_log_file (str): Path to log accuracy metrics.
        f1macro_log_file (str): Path to log F1 macro scores.
        f1micro_log_file (str): Path to log F1 micro scores.
        batch_size (int): Number of samples to label per iteration.
        annotation_budget (int): Maximum number of annotations allowed.
        run_id (int): Unique identifier for the current run.
        testSentences (List[str]): List of test set sentences.
        testLabels (List[str]): List of labels corresponding to the test set sentences.
        id_to_ngrams (Dict[int, List[Tuple[str]]]): Dictionary mapping unique IDs to their corresponding n-grams.

    Returns:
        None
    """
    # Begin active learning loop
    iteration = 2
    all_seen_ngrams = set() 
    while len(current_unlabeled_pool) > (len(initial_unlabeled_pool) - annotation_budget):
        #print(f"Iteration {iteration} - Remaining unlabeled pool: {len(current_unlabeled_pool)}")

        # Get the sentences of the current unlabeled pool
        unlabeled_sentences = {
            unique_id: df[df['unique_id'] == unique_id][text_column].values[0] 
            for unique_id in current_unlabeled_pool
        }

        # Get the next BATCH_SIZE sentences to 'label' based on unseen n-gram weights
        weights, selectedIDs, seen_ngrams = sentence_weights(
            unlabeled_sentences, id_to_ngrams, all_seen_ngrams, batch_size, I=1
        )
        
        # Print the top 3 sentences with the highest weights
        top_3 = list(weights.items())[:3]
        print(f"run {run_id}, iteration {iteration}, {MAX_NGRAM}-grams")
        print("\nTop 3 sentences with the highest weights:")
        for unique_id, weight in top_3:
            sentence = unlabeled_sentences[unique_id]
            print(f"Weight: {weight:.4f}, Sentence: {sentence}\n")
        
        # Update all seen n-grams with the n-grams seen in this iteration
        all_seen_ngrams.update(seen_ngrams)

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

        # Train the model with the selected instances
        y_pred = train_model(
            cumulativeSentences, 
            cumulativeLabels, 
            testSentences,
            testLabels,
            output_dir=f"/shared/25abk2/thesis/AL_models/ngram/{MODEL}_saved_models/",
        )

        # Evaluate the model
        test_accuracy = accuracy_score(testLabels, y_pred)
        test_f1_macro = f1_score(testLabels, y_pred, average='macro')
        test_f1_micro = f1_score(testLabels, y_pred, average='micro')
        
        print(f"\nActive Learning run {run_id} iteration {iteration} - Test Set Metrics")
        print(f"Accuracy: {test_accuracy:.4f}")
        print(f"F1: {test_f1_macro:.4f}")

        # Compute Confusion Matrix
        print_confusion_matrix(testLabels, y_pred)
        
        print("\nLabel Distribution in Entire Test Set:")
        test_label_counts = Counter(testLabels)
        for label, count in sorted(test_label_counts.items()):
            print(f"Label {label}: {count} instances")

        print("\nPredicted Label Distribution on Test Data:")
        pred_test_label_counts = Counter(y_pred)
        for label, count in sorted(pred_test_label_counts.items()):
            print(f"Label {label}: {count} instances")
        
        # Log the evaluation metrics
        # log_accuracy(accuracy_log_file, f"Iteration {iteration}: accuracy = {test_accuracy}")
        log_accuracy(f1macro_log_file, f"Iteration {iteration}: F1 macro score = {test_f1_macro}")
        # log_accuracy(f1micro_log_file, f"Iteration {iteration}: F1 micro score = {test_f1_micro}")

        print(f"Iteration {iteration} - Total seen n-grams: {len(all_seen_ngrams)}")

        iteration += 1

    print(f"Run {run_id} active learning loop complete.")


def main_workflow(run_id: int) -> None:
    """
    Runs the full active learning pipeline, including dataset initialization, seed labeling, 
    and iterative model updates.

    Steps:
    - Loads dataset configurations.
    - Splits data into training and testing sets.
    - Performs an initial round of labeling (seed labeling).
    - Runs the active learning loop for iterative labeling.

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
    accuracy_log_file = initialize_log(current_dir, "ngram", "accuracy", dataset_name, run_id, MAX_NGRAM)
    f1macro_log_file = initialize_log(current_dir, f"ngram{RUN_TYPE}", "f1-macro", dataset_name, run_id, MAX_NGRAM)
    f1micro_log_file = initialize_log(current_dir, "ngram", "f1-micro", dataset_name, run_id, MAX_NGRAM)

    # Define test and train data
    train_filepath = TRAIN_FILEPATH
    test_filepath = TEST_FILEPATH
    train_dataframe = pd.read_csv(train_filepath)
    test_dataframe = pd.read_csv(test_filepath)
    trainIDs = train_dataframe["unique_id"].tolist()
    testIDs = test_dataframe["unique_id"].tolist()

    # Generate n-grams for all samples
    id_to_ngrams = generate_ngrams(train_filepath, MAX_NGRAM, config["text_column"])

    current_unlabeled_pool, initial_unlabeled_pool = trainIDs, trainIDs
    testSentences, testLabels = extract_test_data(test_dataframe, testIDs, config["text_column"], config["label_column"])

    batch_size = BATCH_SIZE_FOMC
    annotation_budget = ANNOTATION_BUDGET_FOMC

    # Perform seed labeling
    cumulativeLabels, cumulativeSentences, current_unlabeled_pool = seed_labeling(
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
        id_to_ngrams=id_to_ngrams
    )

    print(f"Run {run_id} completed in {time.time() - start_time:.2f} seconds.")


if __name__ == "__main__":
    save_folder = "/shared/25abk2/thesis/AL_models/ngram/ngram_configs/"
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