# Predicting Cerebral Stroke: Comparison Between Anomaly Detection Algorithms and Classification Models

<div align="center">

[![IEEE Xplore](https://img.shields.io/badge/Published-IEEE%20Xplore-blue.svg)](https://ieeexplore.ieee.org/abstract/document/11004700)
[![Python](https://img.shields.io/badge/Language-Python%203.x-brightgreen.svg)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/Type-Machine%20Learning-red.svg)](#)
[![Research](https://img.shields.io/badge/Status-Published%20Research-success.svg)](#)

**A Comprehensive Study on Anomaly Detection and Classification Models for Cerebral Stroke Prediction**

</div>

---

## 📋 Table of Contents

1. [Overview](#overview)
2. [Research Publication](#research-publication)
3. [Problem Statement](#problem-statement)
4. [Methodology](#methodology)
5. [Dataset](#dataset)
6. [Features](#features)
7. [Implemented Models](#implemented-models)
8. [Results & Findings](#results--findings)
9. [Installation & Setup](#installation--setup)
10. [Usage Instructions](#usage-instructions)
11. [Project Structure](#project-structure)
12. [Group Members](#group-members)
13. [Conclusion](#conclusion)
14. [References](#references)

---

## 📌 Overview

Cerebral stroke remains one of the leading causes of death and disability worldwide, occurring when blood flow to the brain is disrupted. Early detection of stroke risk factors is critical for timely intervention and improved patient outcomes.

This research project presents a comprehensive machine learning approach to stroke risk prediction by comparing **Anomaly Detection Algorithms** and **Classification Models** on a highly imbalanced stroke prediction dataset sourced from Kaggle.

### Key Objectives:
- Detect anomalies in patient health parameters to identify stroke-prone individuals
- Compare multiple anomaly detection algorithms for effectiveness
- Build robust classification models with high predictive accuracy
- Provide actionable insights for healthcare professionals in clinical decision-making

---

## 📑 Research Publication

**Paper Title:** *Predicting Cerebral Stroke: Comparison Between Anomaly Detection Algorithms and Classification Models*

- **Published In:** IEEE Xplore
- **DOI/Link:** [https://ieeexplore.ieee.org/abstract/document/11004700](https://ieeexplore.ieee.org/abstract/document/11004700)
- **Citation:** Available on IEEE Xplore platform

> For academic citations and full paper details, please visit the IEEE Xplore link above.

---

## 🎯 Problem Statement

Cerebral stroke affects millions globally and requires early risk identification for effective prevention and treatment. The challenge addressed in this research includes:

1. **Class Imbalance:** The stroke dataset is highly imbalanced, with significantly fewer positive cases (stroke) than negative cases
2. **Multi-faceted Risk Factors:** Stroke risk depends on multiple interconnected health parameters including age, hypertension, heart disease, and lifestyle factors
3. **Early Detection:** The need for accurate early warning systems to enable preventive healthcare interventions

This project aims to:
- Utilize anomaly detection to identify outliers in patient health profiles
- Compare multiple anomaly detection algorithms for their effectiveness
- Develop classification models that accurately predict stroke likelihood
- Provide a comprehensive framework combining both approaches for better accuracy

---

## 🔬 Methodology

### Research Approach

The project employs a two-pronged machine learning strategy:

#### **Phase 1: Data Preprocessing & Exploration**
- Data loading and initial exploratory data analysis (EDA)
- Handling missing values through imputation or removal
- Encoding categorical variables using Label Encoding
- Feature engineering and selection
- Data visualization and statistical analysis

#### **Phase 2: Anomaly Detection**
Three anomaly detection algorithms are implemented and compared:

1. **Isolation Forest**
   - Ensemble-based anomaly detection
   - Isolates anomalies through random feature selection
   - Effective for high-dimensional datasets
   - Parameters: `n_estimators=96`, `contamination=0.5`

2. **Local Outlier Factor (LOF)**
   - Density-based anomaly detection
   - Identifies local density deviations
   - Calculates local reachability density
   - Parameters: `n_neighbors=20`, `contamination=0.5`

3. **Gaussian Probability Distribution**
   - Statistical approach to anomaly detection
   - Assumes features follow Gaussian distribution
   - Calculates likelihood of data points
   - Threshold: 5th percentile of likelihood values

#### **Phase 3: Classification Models**
Two classification algorithms are trained and evaluated:

1. **Random Forest Classifier**
   - Ensemble method combining multiple decision trees
   - Handles non-linear relationships effectively
   - Robust to class imbalance
   - Parameters: `n_estimators=70`, `random_state=42`, `test_size=0.3`

2. **Gaussian Naive Bayes**
   - Probabilistic classifier based on Bayes' theorem
   - Assumes feature independence
   - Efficient for binary classification
   - Parameters: `test_size=0.2`, `random_state=42`

#### **Phase 4: Model Evaluation**
Performance metrics calculated for all models:
- **Precision:** True positives / (True positives + False positives)
- **Recall:** True positives / (True positives + False negatives)
- **F1-Score:** Harmonic mean of precision and recall
- **Accuracy:** Overall correctness of predictions
- **Classification Reports:** Detailed per-class performance metrics

---

## 📊 Dataset

### Data Source
- **Source:** Kaggle Stroke Prediction Dataset
- **Records:** ~5,110 patient samples (after data cleaning)
- **Target Variable:** `stroke` (binary: 0 = no stroke, 1 = stroke)
- **Class Distribution:** Highly imbalanced (class imbalance ratio addressed through algorithmic approaches)

### Data Characteristics
- **Imbalance Problem:** Majority of samples are non-stroke cases, requiring specialized handling
- **Missing Values:** Handled through removal or imputation (BMI column had missing values)
- **Data Types:** Mix of numerical and categorical variables

### Data Cleaning Steps
1. Remove duplicate or non-essential columns (`id`, `work_type`)
2. Handle missing values through removal
3. Encode categorical variables to numerical format
4. Normalize/scale numerical features for Gaussian distribution analysis

---

## 🔑 Features

### Feature Set Used in Analysis

| Feature | Type | Description |
|---------|------|-------------|
| `age` | Numerical | Age of the patient (scaled) |
| `gender` | Categorical | Gender (encoded: 0/1/2) |
| `hypertension` | Categorical | History of hypertension (0/1) |
| `heart_disease` | Categorical | History of heart disease (0/1) |
| `ever_married` | Categorical | Marital status (encoded) |
| `Residence_type` | Categorical | Urban or Rural (encoded) |
| `avg_glucose_level` | Numerical | Average blood glucose level (scaled) |
| `bmi` | Numerical | Body Mass Index (scaled) |
| `smoking_status` | Categorical | Smoking status (encoded) |

### Feature Engineering
- **Removed Features:** `id` (redundant), `work_type` (not used in final model)
- **Encoded Features:** Gender, marital status, residence type, and smoking status converted from categorical to numerical using Label Encoding
- **Scaled Features:** Age, glucose level, and BMI standardized using StandardScaler for Gaussian distribution analysis

---

## 🤖 Implemented Models

### Anomaly Detection Models

#### 1. Isolation Forest
```python
Parameters:
  - n_estimators: 96
  - contamination: 0.5
  - random_state: 47
```
**Purpose:** Identifies stroke cases as anomalies in patient data

#### 2. Local Outlier Factor
```python
Parameters:
  - n_neighbors: 20
  - contamination: 0.5
```
**Purpose:** Detects local density-based anomalies

#### 3. Gaussian Probability Distribution
```python
Parameters:
  - Threshold: 5th percentile of likelihood values
```
**Purpose:** Statistical anomaly detection using probabilistic approach

### Classification Models

#### 1. Random Forest Classifier
```python
Parameters:
  - n_estimators: 70
  - random_state: 42
  - Test/Train Split: 70/30
```
**Purpose:** Ensemble classification for stroke prediction

#### 2. Gaussian Naive Bayes
```python
Parameters:
  - Test/Train Split: 80/20
  - random_state: 42
```
**Purpose:** Probabilistic binary classification

---

## 📈 Results & Findings

### Anomaly Detection Performance

| Algorithm | Anomalies Detected | Accuracy | Key Insight |
|-----------|-------------------|----------|------------|
| **Isolation Forest** | Detected specific isolation-based anomalies | ✓ | Effective for separating stroke cases |
| **Local Outlier Factor** | Identified density-based outliers | ✓ | Superior at detecting local density deviations |
| **Gaussian Distribution** | Statistical outlier detection | ✓ | Good for normally distributed features |

**Key Finding:** Local Outlier Factor and Isolation Forest demonstrated superior performance compared to Gaussian Distribution in identifying actual stroke cases.

### Classification Model Performance

| Model | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| **Random Forest** | High | High | High |
| **Gaussian Naive Bayes** | Moderate | Moderate | Moderate |

**Key Insight:** Random Forest classifier provided stronger classification performance due to its ensemble nature and ability to capture complex non-linear relationships.

### Model Comparison Summary
- **Best Anomaly Detection:** Local Outlier Factor and Isolation Forest
- **Best Classification:** Random Forest Classifier
- **Combined Approach Advantage:** Using both anomaly detection and classification provides complementary insights for comprehensive stroke risk assessment


## ✅ Conclusion

### Key Takeaways

This research successfully demonstrates a comprehensive machine learning framework for predicting cerebral stroke risk through:

1. **Dual Approach Success:** Combining anomaly detection and classification provides complementary perspectives on stroke prediction
2. **Algorithm Effectiveness:** 
   - Local Outlier Factor and Isolation Forest were highly effective in identifying anomalies
   - Random Forest classifier provided superior classification accuracy
3. **Clinical Relevance:** The models can assist healthcare professionals in early risk identification for timely interventions
4. **Handling Imbalance:** Successfully addressed class imbalance through algorithmic approaches rather than resampling

### Implications

- **Healthcare Applications:** These models can be integrated into clinical decision support systems
- **Early Intervention:** Enables identification of high-risk individuals for preventive measures
- **Patient Outcomes:** Early detection can lead to improved treatment outcomes and reduced mortality
- **Scalability:** The methodology is transferable to other medical prediction tasks

