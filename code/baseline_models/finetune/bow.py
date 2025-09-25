"""
Developer: Katie Keith

This script runs the BOW LogReg baseline for the final results table 
"""

import pandas as pd
import numpy as np
import argparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')
from collections import Counter

TASKS = ['1_opinion', '2_mp', '3_mp_context', '4_stance_nli', '5_stance_nli_context']
# When we convert the context tasks to binary tasks 
CONTEXT_TASKS_REPLACE = {"sentence": "yes", "utterance": "no", "-5 sentences": "no", "-200+ tokens": "no"}

task2valid = { #valid labels for the task 
    1: ["yes", "no"],
    2: ["yes", "no"],
    3: ["yes", "no"],
    4: ["entailment", "contradiction", "neutral"],
    5: ["yes", "no"]
}

def go_one_task(df, colmn_name, full_print = False):
    
    # Check the target column values
    if full_print: print(f"\nTarget column {colmn_name} unique values:")
    if full_print: print(df[colmn_name].value_counts())
    
    # Prepare X (sentence) and Y (1_opinion)
    X = df['sentence']
    assert not X.isin(['']).any(), "There are empty strings in the 'sentence' column."
    y = df[colmn_name]
    
    if full_print: print(f"Y shape: {y.shape}")
    
    # Initialize 4-fold cross validation
    if full_print: print("\nInitializing 4-fold cross validation...")
    kfold = KFold(n_splits=4, shuffle=True, random_state=42)
    
    # Initialize CountVectorizer for Bag of Words
    if full_print: print("\nInitializing CountVectorizer...")
    vectorizer = CountVectorizer(
        ngram_range=(1, 1),  # Unigrams only
        max_features=1000,    # Limit features to prevent overfitting
        stop_words='english', # Remove common English stop words
        min_df=5,            # Minimum document frequency
    )
    
    # Initialize Logistic Regression model
    if full_print: print("\nInitializing Logistic Regression model...")
    model = LogisticRegression(
        solver='lbfgs',
        max_iter=1000,
        random_state=42,
        class_weight='balanced',  # Handle class imbalance
        penalty="l2", 
        C=1.0  # Strong L2 reg
    )
    
    # Lists to store predictions and true labels from all folds
    all_y_true = []
    all_y_pred = []
    
    if full_print:  print("\n" + "="*60)
    if full_print: print("4-FOLD CROSS VALIDATION RESULTS")
    if full_print: print("="*60)
    
    # Perform cross validation
    for fold, (train_idx, test_idx) in enumerate(kfold.split(X), 1):
        if full_print: print(f"\n--- FOLD {fold} ---")
        
        # Split data for this fold
        X_train_fold = X.iloc[train_idx]
        X_test_fold = X.iloc[test_idx]
        y_train_fold = y.iloc[train_idx]
        y_test_fold = y.iloc[test_idx]
        
        if full_print: print(f"Training set size: {len(X_train_fold)}")
        if full_print: print(f"Test set size: {len(X_test_fold)}")
        
        # Vectorize the text data for this fold
        if full_print: print("Vectorizing training data...")
        X_train_vectors = vectorizer.fit_transform(X_train_fold)
        if full_print: print(f"Training vectors shape: {X_train_vectors.shape}")
        
        if full_print: print("Vectorizing test data...")
        X_test_vectors = vectorizer.transform(X_test_fold)
        if full_print: print(f"Test vectors shape: {X_test_vectors.shape}")
        
        # Train model on this fold
        if full_print: print("Training Logistic Regression model...")
        model.fit(X_train_vectors, y_train_fold)
        
        # Make predictions on test set
        if full_print: print("Making predictions...")
        y_pred_fold = model.predict(X_test_vectors)
        
        # Store predictions and true labels for overall metrics
        all_y_true.extend(y_test_fold)
        all_y_pred.extend(y_pred_fold)
        
        # Compute metrics for this fold
        fold_accuracy = accuracy_score(y_test_fold, y_pred_fold)
        fold_f1 = f1_score(y_test_fold, y_pred_fold, average='weighted')
        
        if full_print: print(f"Fold {fold} - Accuracy: {fold_accuracy:.4f}")
        if full_print: print(f"Fold {fold} - F1 Score (weighted): {fold_f1:.4f}")

        # If we are in the first fold, print the top 10 features
        if fold == 1:
            if full_print: print("\nTop 10 features by absolute coefficient (Fold 1):")
            if hasattr(model, "coef_"):
                # Get feature names from vectorizer
                try:
                    feature_names = vectorizer.get_feature_names_out()
                except AttributeError:
                    feature_names = vectorizer.get_feature_names()
                # For binary classification, coef_ shape is (1, n_features)
                coefs = model.coef_[0]
                top_indices = abs(coefs).argsort()[::-1][:10]
                for idx in top_indices:
                    if full_print: print(f"{feature_names[idx]}: {coefs[idx]:.4f}")
            else:
                if full_print: print("Model does not have coef_ attribute.")
    
    # Compute overall metrics across all folds
    if full_print: print("\n" + "="*60)
    if full_print: print("OVERALL METRICS ACROSS ALL FOLDS")
    if full_print: print("="*60)
    
    overall_accuracy = accuracy_score(all_y_true, all_y_pred)
    overall_f1 = f1_score(all_y_true, all_y_pred, average='weighted')
    overall_precision = precision_score(all_y_true, all_y_pred, average='weighted')
    overall_recall = recall_score(all_y_true, all_y_pred, average='weighted')
    
    if full_print: print(f"\nOverall Accuracy: {overall_accuracy:.4f}")
    if full_print: print(f"Overall F1 Score (weighted): {overall_f1:.4f}")
    if full_print: print(f"Overall Precision (weighted): {overall_precision:.4f}")
    if full_print: print(f"Overall Recall (weighted): {overall_recall:.4f}")
    
    # # Detailed classification report
    # print("\nDETAILED CLASSIFICATION REPORT (All Folds Combined):")
    # print(classification_report(all_y_true, all_y_pred))
    
    # # Confusion Matrix
    # print("\nCONFUSION MATRIX (All Folds Combined):")
    # cm = confusion_matrix(all_y_true, all_y_pred)
    # print(cm)
    
    if full_print: print(f"\nTotal samples evaluated: {len(all_y_true)}")
    if full_print: print("Cross validation completed successfully!")
    return np.round(overall_accuracy, 2), np.round(overall_f1, 2)

def main(full_print = False, print_f1 = False): 
    print("Loading opfed_v1.csv data...")
    
    # Load the dataset
    df = pd.read_csv('../../../data/opfed_v1.csv')
    
    if full_print: print(f"Dataset shape: {df.shape}")
    if full_print: print(f"Columns: {list(df.columns)}") 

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
        
        # Now send thru logistic regression
        acc, f1 =go_one_task(df_subset, colmn_name, full_print=full_print)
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
    print("***"*20)# Same subset as evaluate.py 

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--f1", help="if true, prints out weighted f1 for latex", action='store_true')
    parser.add_argument("--full_print", help="if true, prints out all info", action='store_true')
    args = parser.parse_args()
    main(print_f1=args.f1, full_print=args.full_print)
