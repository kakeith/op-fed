"""
Developer: Alisa Kanganis 

This script runs the random AL algorithm (to compare to AL) 
"""

from typing import List, Dict, List, Tuple
import pandas as pd
import sys
import os
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, confusion_matrix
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


RUN_TYPE = "_modern" # "_75-25"
MODEL = "modern" # modern or roberta 
DATASET_NAME = "stance"  # mnli or fomc or stance
# TRAIN_FILEPATH = "/shared/25abk2/thesis/simulation_fomc_TDW/augmented_TDW_train_binary.csv"
# TEST_FILEPATH = "/shared/25abk2/thesis/simulation_fomc_TDW/augmented_TDW_test_binary.csv"
TRAIN_FILEPATH = "/shared/25abk2/thesis/stance_data/augmented_25-75_vast_train.csv"
TEST_FILEPATH = "/shared/25abk2/thesis/stance_data/augmented_25-75_vast_test.csv"
# TRAIN_FILEPATH = "/shared/25abk2/thesis/stance_data/augmented_vast_train.csv" # 90/10
# TEST_FILEPATH = "/shared/25abk2/thesis/stance_data/augmented_vast_test.csv" # 90/10

BATCH_SIZE_FOMC = 50
ANNOTATION_BUDGET_FOMC = 1000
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
    testLabels: List[str],
    output_dir="/shared/25abk2/thesis/AL_models/random/roberta_saved_models/",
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

    # Load the tokenizer and model
    if (MODEL == "roberta"):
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
        # metric_for_best_model="eval_f1",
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
    predictions = []
    for sentence in testSentences:
        inputs = tokenizer(sentence, return_tensors="pt", truncation=True, padding="max_length", max_length=512).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            pred_label = torch.argmax(outputs.logits, dim=-1).cpu().item()
        predictions.append(pred_label)

    return predictions


def active_learning_loop(
    train_df: pd.DataFrame, 
    test_df: pd.DataFrame, 
    trainIDs: List[str], 
    testIDs: List[str], 
    text_column: str, 
    label_column: str, 
    accuracy_log_file: str, 
    f1macro_log_file: str, 
    f1micro_log_file: str, 
    batch_size: int, 
    annotation_budget: int, 
    run_id: int
) -> None:
    """
    Runs an active learning loop to iteratively select, label, and train a model.

    The loop:
    - Selects instances randomly for labeling.
    - Adds selected instances to the labeled dataset.
    - Trains the model using the updated labeled dataset.
    - Evaluates the model performance.
    - Continues until the annotation budget is reached.

    Args:
        train_df (pd.DataFrame): DataFrame containing the training dataset.
        test_df (pd.DataFrame): DataFrame containing the test dataset.
        train_ids (List[str]): List of unique IDs for training instances.
        test_ids (List[str]): List of unique IDs for test instances.
        text_column (str): Column name containing text data.
        label_column (str): Column name containing label data.
        accuracy_log_file (str): Path to file for logging accuracy.
        f1macro_log_file (str): Path to file for logging F1 macro scores.
        f1micro_log_file (str): Path to file for logging F1 micro scores.
        batch_size (int): Number of instances selected in each iteration.
        annotation_budget (int): Maximum number of instances to label.
        run_id (int): Unique identifier for the current run.

    Returns:
        None
    """
    all_train_sentences = train_df[text_column].to_list()
    all_train_labels = train_df[label_column].to_list()
    
    cumulativeSentences, cumulativeLabels = [], []
    current_unlabeled_pool = trainIDs.copy()
    testSentences, testLabels = extract_test_data(test_df, testIDs, text_column, label_column)

    iteration = 1
    while len(current_unlabeled_pool) > (len(trainIDs) - annotation_budget):
        # Query the next batch 
        selectedIDs, selectedSentences, selectedLabels = random_query(current_unlabeled_pool, batch_size, train_df, text_column, label_column)
        cumulativeSentences.extend(selectedSentences)
        cumulativeLabels.extend(selectedLabels)
        current_unlabeled_pool = [id for id in current_unlabeled_pool if id not in selectedIDs]
        print("unlabeled pool size: ", len(current_unlabeled_pool))

        # Train the model on updated labeled pool and get label predictions
        y_pred_test = train_model(
            cumulativeSentences, 
            cumulativeLabels, 
            testSentences,
            testLabels,
            output_dir=f"/shared/25abk2/thesis/AL_models/random/{MODEL}_saved_models/",
        )
        
        # Evaluate the model
        test_accuracy = accuracy_score(testLabels, y_pred_test)
        test_f1_macro = f1_score(testLabels, y_pred_test, average='macro')
        
        # Compute Confusion Matrix
        cm = confusion_matrix(testLabels, y_pred_test)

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
        
        cm = confusion_matrix(testLabels, y_pred_test)
        tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (None, None, None, None)
        print(f"True Positives (TP Label 1): {tp}")
        print(f"False Positives (FP Label 1): {fp}")
        print(f"False Negatives (FN Label 1): {fn}")

        print(f"\nActive Learning run {run_id} iteration {iteration} - Test Set Metrics")
        print(f"Accuracy: {test_accuracy:.4f}")
        print(f"F1: {test_f1_macro:.4f}")
        
        # Log the evaluation metrics
        # log_accuracy(accuracy_log_file, f"Iteration {iteration}: accuracy = {test_accuracy}")
        log_accuracy(f1macro_log_file, f"Iteration {iteration}: F1 macro score = {test_f1_macro}")
        
        # # Train the model with the labeled pool, evaluate on the train set
        # y_pred_train = train_model(
        #     cumulativeSentences, 
        #     cumulativeLabels, 
        #     all_train_sentences,
        #     output_dir="/shared/25abk2/thesis/AL_models/contrastive/roberta_saved_models/",
        # )
        
        # # Evaluate the model
        # train_accuracy = accuracy_score(all_train_labels, y_pred_train)
        # train_f1_macro = f1_score(all_train_labels, y_pred_train, average='macro')
        
        # print(f"\\nActive Learning run {run_id} iteration {iteration} - Entire Train Set Metrics")
        # print(f"Accuracy: {train_accuracy:.4f}")
        # print(f"F1: {train_f1_macro:.4f}")
        
        # # Train the model with the labeled pool, evaluate on the labeled pool? 
        # y_pred_labeled = train_model(
        #     cumulativeSentences, 
        #     cumulativeLabels, 
        #     cumulativeSentences,
        #     output_dir="/shared/25abk2/thesis/AL_models/contrastive/roberta_saved_models/",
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
        
        iteration += 1
    print(f"Run {run_id} active learning loop complete.")


def main_workflow(run_id: int) -> None:
    """
    Runs the complete active learning pipeline.

    This function:
    - Initializes dataset and log files.
    - Loads training and test data.
    - Runs the active learning loop for model training and iterative labeling.

    Args:
        run_id (int): Unique identifier for this execution run.

    Returns:
        None
    """
    print(f"Starting run {run_id}")
    start_time = time.time()
    
    # Initialize dataset, directory, and log files
    dataset_name = DATASET_NAME
    config = dataset_config[dataset_name]
    current_dir = os.path.dirname(os.path.abspath(__file__))
    accuracy_log_file = initialize_log(current_dir, "random", "accuracy", dataset_name, run_id)
    f1macro_log_file = initialize_log(current_dir, f"random{RUN_TYPE}", "f1-macro", dataset_name, run_id)
    f1micro_log_file = initialize_log(current_dir, "random", "f1-micro", dataset_name, run_id)

    # Define test and train data
    train_filepath = TRAIN_FILEPATH
    test_filepath = TEST_FILEPATH
    train_dataframe = pd.read_csv(train_filepath)
    test_dataframe = pd.read_csv(test_filepath)
    trainIDs = train_dataframe["unique_id"].tolist()
    testIDs = test_dataframe["unique_id"].tolist()

    active_learning_loop(
        train_dataframe,
        test_dataframe,
        trainIDs,
        testIDs,
        config["text_column"],
        config["label_column"],
        accuracy_log_file,
        f1macro_log_file,
        f1micro_log_file,
        BATCH_SIZE_FOMC,
        ANNOTATION_BUDGET_FOMC,
        run_id,
    )
    print(f"Run {run_id} completed in {time.time() - start_time:.2f} seconds.")

if __name__ == "__main__":
    save_folder = "/shared/25abk2/thesis/AL_models/random/random_configs/"
    os.makedirs(save_folder, exist_ok=True)
    current_time = datetime.today().strftime('%Y-%m-%d_%H-%M-%S')
    yaml_filename = f"config_{current_time}.yaml"
    file_path = os.path.join(save_folder, yaml_filename)
    print(file_path)
    
    print("CURRENT TIME IS ", current_time)
    
    # Configuration dictionary
    config = {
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
        ANNOTATION_BUDGET_FOMC = 50

    num_runs = 5
    for run_id in range(1, num_runs + 1):
        main_workflow(run_id)