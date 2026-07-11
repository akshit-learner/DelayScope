# DelayScope

An end-to-end Machine Learning project that predicts flight delays using a trained XGBoost model and provides an interactive Streamlit dashboard for inference and model exploration.

---

## Overview

This project consists of a complete machine learning workflow, including:

- Model training pipeline
- Feature vectorization using `DictVectorizer`
- Trained XGBoost model
- Interactive Streamlit dashboard
- Model evaluation reports
- Feature importance analysis

The repository includes all required artifacts to run the application and reproduce the trained model.

---

## Features

- Interactive Streamlit dashboard
- Flight delay prediction using a trained XGBoost model
- Pre-trained model for immediate inference
- Dropdown-based input selection
- Feature vectorization using `DictVectorizer`
- Model evaluation metrics
- Feature importance report
- Sample dataset for data exploration

---

## Tech Stack

| Category | Technology |
|----------|------------|
| Language | Python |
| Machine Learning | XGBoost |
| Dashboard | Streamlit |
| Feature Engineering | DictVectorizer |
| Data Processing | Pandas |
| Model Serialization | Pickle |

---

## Project Structure

```text
.
├── app/
│   └── app.py                   # Streamlit dashboard
│
├── data/
│   └── reference_sample.csv      # Sample training data for Data Explorer
│
├── models/
│   ├── model.pkl                 # Trained XGBoost model
│   ├── dv.pkl                    # Fitted DictVectorizer
│   └── options.pkl               # Dropdown options (airlines, airports)
│
├── reports/
│   ├── metrics.json              # Evaluation results
│   └── feature_importance.csv    # Gain-based feature importance
│
├── training/
│   └── train_model.py            # Training & evaluation pipeline
│
└── requirements.txt
```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/your-repository-name.git
```

### 2. Navigate to the project

```bash
cd your-repository-name
```

### 3. Create a virtual environment (Optional)

Windows

```bash
python -m venv venv
venv\Scripts\activate
```

Linux/macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Run the Application

```bash
streamlit run app/app.py
```

The Streamlit application will launch in your default web browser.

---

## Train the Model

To retrain the model:

```bash
python training/train_model.py
```

This regenerates the trained model and evaluation artifacts.

---

## Repository Contents

### Application

```
app/app.py
```

Contains the Streamlit dashboard for running predictions.

### Models

```
models/model.pkl
```

Serialized trained XGBoost model.

```
models/dv.pkl
```

Saved DictVectorizer used during training.

```
models/options.pkl
```

Dropdown options used by the dashboard.

### Reports

```
reports/metrics.json
```

Stores model evaluation results.

```
reports/feature_importance.csv
```

Contains gain-based feature importance values.

### Data

```
data/reference_sample.csv
```

Sample dataset used for the Data Explorer.

---

## Requirements

Install all dependencies using:

```bash
pip install -r requirements.txt
```

---

## Project Workflow

```
Training Data
      │
      ▼
Data Preparation
      │
      ▼
Feature Vectorization
      │
      ▼
XGBoost Training
      │
      ▼
Model Evaluation
      │
      ▼
Model Serialization
      │
      ▼
Streamlit Dashboard
      │
      ▼
Prediction
```

---

## Output Files

| File | Description |
|------|-------------|
| model.pkl | Trained XGBoost model |
| dv.pkl | Fitted DictVectorizer |
| options.pkl | Dashboard dropdown values |
| metrics.json | Model evaluation metrics |
| feature_importance.csv | Feature importance report |

