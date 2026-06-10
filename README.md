# Cognetix Titanic Survival Prediction

## Project Overview

This project focuses on predicting whether a passenger survived the Titanic disaster using Machine Learning. The objective is to understand the complete workflow of a classification-based ML project, starting from data preprocessing and ending with model evaluation and visualization.

Three classification algorithms were trained and compared:

* Logistic Regression
* Decision Tree Classifier
* Random Forest Classifier

The best-performing model was selected based on evaluation metrics and saved for future predictions.

---

## Project Objective

The main objective of this project is to build a machine learning model that can predict passenger survival using demographic and travel-related information.

This project also helps in understanding:

* Data preprocessing
* Handling missing values
* Feature engineering
* Feature scaling
* Classification algorithms
* Model evaluation
* Data visualization

---

## Dataset Information

The dataset contains information about Titanic passengers and whether they survived or not.

### Target Variable

* Survived
  * 0 = Did Not Survive
  * 1 = Survived

### Features Used

* Pclass
* Sex
* Age
* SibSp
* Parch
* Fare
* Embarked
* FamilySize
* IsAlone

---

## Steps Followed

### 1. Data Loading

* Loaded the Titanic dataset using Pandas.
* Examined dataset shape and column information.
* Checked data types and missing values.

### 2. Exploratory Data Analysis (EDA)

Several visualizations were created to understand the dataset:

* Survival Distribution
* Survival by Gender
* Survival by Passenger Class
* Survival by Age Group
* Correlation Heatmap

### 3. Data Preprocessing

* Filled missing Age values using the median.
* Filled missing Embarked values using the mode.
* Removed unnecessary columns:
  * PassengerId
  * Name
  * Ticket
  * Cabin
* Encoded categorical features using LabelEncoder.

### 4. Feature Engineering

Additional features were created to improve model performance:

* FamilySize
* IsAlone

### 5. Feature Scaling

* Applied StandardScaler to normalize feature values before model training.

### 6. Model Training

The dataset was split into training and testing sets using an 80:20 ratio.

The following models were trained:

* Logistic Regression
* Decision Tree Classifier
* Random Forest Classifier

### 7. Model Evaluation

The models were evaluated using:

* Accuracy Score
* Precision Score
* Recall Score
* F1 Score
* Confusion Matrix
* Classification Report

A model comparison graph was generated to compare the performance of all trained models.

### 8. Feature Importance Analysis

Random Forest feature importance was used to identify which features contributed most to survival prediction.

---

## Model Performance

The trained models were compared using Accuracy, Precision, Recall, and F1 Score.

Logistic Regression achieved the best overall performance and was selected as the final model for deployment and future predictions.

---

## Generated Files

The project automatically generates and saves the following files:

* survival_distribution.png
* survival_by_gender.png
* survival_by_class.png
* survival_by_age.png
* correlation_heatmap1.png
* model_comparison.png
* feature_importance.png
* best_titanic_model.pkl
* scaler.pkl

---

## How to Run the Project

### 1. Create a Virtual Environment

```bash
python -m venv myenv
```

### 2. Activate the Virtual Environment

Windows:

```bash
myenv\Scripts\activate
```

### 3. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 4. Run the Project

```bash
python model.py
```

---

## Requirements

The project uses the following libraries:

* pandas
* numpy
* matplotlib
* seaborn
* scikit-learn
* joblib

---

## Key Findings

* Female passengers had a significantly higher survival rate than male passengers.
* First-class passengers were more likely to survive compared to third-class passengers.
* Passengers travelling alone generally had lower survival rates.
* Family-related features provided useful information for prediction.
* Logistic Regression delivered the best overall classification performance on the dataset.

---

## Conclusion

This project demonstrates a complete Machine Learning classification workflow using the Titanic dataset. It covers data preprocessing, feature engineering, model training, evaluation, visualization, and model persistence while maintaining a simple and beginner-friendly implementation.
