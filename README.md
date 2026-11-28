# Sonar Rock vs. Mine Prediction

A machine learning project that classifies underwater SONAR signals to distinguish between rocks (`R`) and metal cylinders/mines (`M`) using a Logistic Regression model.

## Overview

Submarines and underwater vessels rely on sonar signals bounced off objects to navigate and detect hazards. This project trains a binary classification model on sonar frequency data, achieving **~76.2% accuracy** on unseen test data.

## Dataset

* **Source File:** `datasets/sonar_rocvsmine_data.csv`
* **Dimensions:** 207 rows × 61 columns
* **Features:** 60 numerical columns (`float64`) representing energy within specific frequency bands over time.
* **Target:** Categorical label indicating **Mine (`M`)** or **Rock (`R`)**

## Tech Stack

* **Python 3**
* **NumPy & Pandas:** Data loading, manipulation, and statistical exploration.
* **Scikit-Learn:** Train-test splitting (`train_test_split`), model training (`LogisticRegression`), and evaluation (`accuracy_score`).

## Workflow

1. **Data Exploration & Preprocessing:**
   * Inspected dataset shape, summary statistics, missing values (none present), and class distribution.
   * Separated the 60 feature columns (`X`) from the target label (`y`).
2. **Train-Test Split:** Split the data into **90% training** (186 samples) and **10% testing** (21 samples) using stratified sampling (`stratify=y`) to preserve class balance.
3. **Model Training:** Fitted a standard Logistic Regression classifier on the training set.
4. **Evaluation:** Evaluated model performance on the test set, resulting in an accuracy score of **0.7619** (~76.2%).
5. **Predictive System:** Includes an inference script that reshapes a 60-feature input tuple into a NumPy array and outputs whether the detected object is a rock or a mine.
