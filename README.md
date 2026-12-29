# Bangalore House Price Prediction

This repository contains a complete end-to-end Machine Learning pipeline to predict real estate prices in Bengaluru, India. Using a dataset containing various real estate features, the project covers extensive data cleaning, feature engineering, statistical outlier removal, and pipeline-based model training.

## Table of Contents

* [Dataset Overview]
* [Project Workflow]
* [Key Features & Engineering]
* [Outlier Removal Strategy]
* [Model & Pipeline Architecture]
* [Installation & Usage]

---

## Dataset Overview

The dataset (`Bengaluru_House_Data.csv`) contains information on 13,320 property listings with 9 initial features:

* **area_type**: Description of the area (Super built-up, Plot, Built-up, Carpet)
* **availability**: Ready to move or specific possession date
* **location**: Location of the property in Bengaluru
* **size**: Number of bedrooms/BHK
* **society**: Residential society name
* **total_sqft**: Total size of the property in square feet
* **bath**: Number of bathrooms
* **balcony**: Number of balconies
* **price**: Target variable (Price in Lakhs INR)

---

## Project Workflow

### 1. Data Cleaning & Feature Dropping

* Highly sparse and less influential columns (`area_type`, `society`, `balcony`, `availability`) were dropped to reduce dimensionality and focus on core pricing drivers.
* Missing values in critical rows were imputed (e.g., filling missing `bath` entries with the median value).

### 2. Feature Engineering

* **BHK Extraction**: Extracted integer values from the string-based `size` column to standardize bedroom counts.
* **Square Footage Standardization**: Built a custom parsing utility to convert ranges (e.g., `'1020 - 1130'`) into their mathematical mean while handling anomalies.
* **Price Per Square Foot**: Created `price_per_sqft` dynamically to act as a crucial baseline benchmark for outlier filtering.

---

## Outlier Removal Strategy

Real estate data often contains extreme anomalies due to data entry errors or unique luxury properties. The following statistical filters were sequentially applied to keep the model robust:

* **BHK vs Sqft Ratio Threshold**: Removed listings where the square footage per bedroom fell below 300 sqft, filtering out highly unrealistic configurations.
* **Standard Deviation Filter on Price/Sqft**: Grouped data by `location` and removed property entries falling outside $\pm1$ standard deviation ($\sigma$) from that specific location's mean ($\mu$).
* **Cross-BHK Price Cleaning**: Eliminated properties (e.g., a 3 BHK) whose price per square foot was lower than the mean price per square foot of a smaller property (e.g., a 2 BHK) in the exact same location.

> **Result:** The dataset was safely reduced from 13,320 entries to 6,801 highly reliable, clean records for training.

---

## Model & Pipeline Architecture

The machine learning architecture leverages `scikit-learn`'s production-ready pipelines to prevent data leakage and ensure clean preprocessing transitions:

1. **Categorical Encoding**: `OneHotEncoder(handle_unknown='ignore')` applied to the structural `location` feature.
2. **Feature Scaling**: `StandardScaler()` applied across numeric inputs to normalize magnitude variations.
3. **Model**: Linear/Regularized Regression pipelines configured via `make_pipeline`.
4. **Serialization**: The finalized model pipeline is exported into a deployable `RidgeModel.pkl` binary using `pickle`.

---

## Installation & Usage

### Prerequisites

Ensure you have Python 3.11+ installed alongside the required environment libraries listed in `requirements.txt`.

### Step-by-Step Setup

1. **Clone the repository:**
```bash
git clone https://github.com/Yuvika108/Cleaned_Bangalore_House_Data.git
cd Cleaned_Bangalore_House_Data

```


2. **Install dependencies:**
```bash
pip install -r requirements.txt

```


3. **Run the pipeline:**
Execute the training script to clean the data, train the model, and export the tracking artifact:
```bash
python train.py

```
