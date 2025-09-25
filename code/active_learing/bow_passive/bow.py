"""
Developer: Alisa Kanganis 

This script runs the BOW LogReg baselines for the active learning loop 
"""

from typing import List, Tuple, Dict
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, confusion_matrix
from collections import Counter
import os
from datetime import datetime

# Dataset configuration
DATASET_NAME = "" # stance or fomc
TRAIN_FILEPATH = "/shared/25abk2/thesis/simulation_fomc_TDW/augmented_TDW_train_binary.csv"
TEST_FILEPATH = "/shared/25abk2/thesis/simulation_fomc_TDW/augmented_TDW_test_binary.csv"

dataset_config = {
    "fomc": {"text_column": "sentence", "label_column": "label"},
    "stance": {"text_column": "text", "label_column": "label"},
}

print(datetime.now().strftime('%Y-%m-%d %H:%M'))

# Get text and label column names based on dataset
text_column = dataset_config[DATASET_NAME]['text_column']
label_column = dataset_config[DATASET_NAME]['label_column']

# Initialize CountVectorizer
vectorizer = CountVectorizer(ngram_range=(1,1), max_features=500)

# Load datasets and extract text, label columns
train_df = pd.read_csv(TRAIN_FILEPATH)
test_df = pd.read_csv(TEST_FILEPATH)

train_texts = train_df[text_column].tolist()
train_labels = train_df[label_column].tolist()
test_texts = test_df[text_column].tolist()
test_labels = test_df[label_column].tolist()

# Vectorize the text data
print(f"vectorizing {len(train_texts)} train texts.")
X_train = vectorizer.fit_transform(train_texts)
print(f"vectorizing {len(test_texts)} train texts.")
X_test = vectorizer.transform(test_texts)

# Initialize and train Logistic Regression model
print(f"training LR model on {len(train_texts)} training data.")
model = LogisticRegression(solver='lbfgs', max_iter=500)
model.fit(X_train, train_labels)

# Make predictions on test and training data
y_pred_test = model.predict(X_test)
y_pred_train = model.predict(X_train)

# Compute metrics for test and train set
f1_test = f1_score(test_labels, y_pred_test, average="macro")
f1_train = f1_score(train_labels, y_pred_train, average="macro")

print(f"Full supervision metrics on {DATASET_NAME} dataset")
print("F1 Score (Test):", f1_test)
print("F1 Score (Train):", f1_train)

# Confusion Matrix
cm = confusion_matrix(test_labels, y_pred_test)
print("Confusion Matrix:\n", cm)