# TITANIC SURVIVAL PREDICTION

## Complete Explanation + 30 Interview Questions & Answers

### Cognetix Machine Learning Internship

---

# PART 1 — ENVIRONMENT SETUP

## What is a Virtual Environment?

A virtual environment is an **isolated Python workspace**. Imagine you have two projects:

- Project A needs `pandas version 1.3`
- Project B needs `pandas version 2.0`

If you install everything globally (without virtual environments), they will conflict. A virtual environment creates a **separate box** for each project — its own Python, its own packages, completely isolated.

Think of it like separate rooms in a house. What happens in Room A doesn't affect Room B.

## Why Use Virtual Environments?

1. **No conflicts**: Each project has its own package versions.
2. **Clean system**: Your main Python stays untouched.
3. **Reproducibility**: Share `requirements.txt` → anyone gets the same setup.
4. **Professional standard**: Every real internship/job uses virtual environments.

## How to Create a Virtual Environment Named `myenv`

```bash
python -m venv myenv
```

This creates a folder called `myenv/` in your current directory containing:

- A copy of the Python interpreter
- A private `site-packages/` folder for libraries
- Activation scripts

## How to Activate in Windows

**PowerShell:**

```powershell
myenv\Scripts\Activate.ps1
```

If you get an error, run this first:

```powershell
Set-ExecutionPolicy RemoteSigned -Scope CurrentUser
```

**CMD (Command Prompt):**

```cmd
myenv\Scripts\activate.bat
```

After activation you will see `(myenv)` before your prompt:

```
(myenv) C:\Users\YourName\project>
```

## How to Deactivate

```bash
deactivate
```

This returns you to the global Python environment.

## Required pip install Commands

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
```

Or install all at once using requirements.txtspan

**requirements.txt contents:**

```
pandas>=1.5.0
numpy>=1.23.0
matplotlib>=3.5.0
seaborn>=0.12.0
scikit-learn>=1.1.0
joblib>=1.2.0
```

---

# PART 2 — DATASET ANALYSIS (From Your Actual Dataset)

## 1. Dataset Shape

- **Train.csv**: 891 rows × 12 columns
- **Test.csv**: 418 rows × 11 columns (no 'Survived' column — that's what we predict)

## 2. Dataset Columns

| Column      | Description                                    |
| ----------- | ---------------------------------------------- |
| PassengerId | Unique ID for each passenger (1 to 891)        |
| Survived    | TARGET: 0 = Died, 1 = Survived                 |
| Pclass      | Ticket class: 1 = First, 2 = Second, 3 = Third |
| Name        | Full name (contains title like Mr., Mrs.)      |
| Sex         | Gender: male / female                          |
| Age         | Age in years (has missing values)              |
| SibSp       | Number of Siblings/Spouses aboard              |
| Parch       | Number of Parents/Children aboard              |
| Ticket      | Ticket number (alphanumeric)                   |
| Fare        | Ticket price paid                              |
| Cabin       | Cabin number (mostly missing)                  |
| Embarked    | Port: S=Southampton, C=Cherbourg, Q=Queenstown |

## 3. Data Types

- int64 (whole numbers): PassengerId, Survived, Pclass, SibSp, Parch
- float64 (decimals): Age, Fare
- object (text): Name, Sex, Ticket, Cabin, Embarked

## 4. Missing Values

| Column   | Missing Count | Missing % | Action                           |
| -------- | ------------- | --------- | -------------------------------- |
| Age      | 177           | 19.9%     | Fill with median per Title group |
| Cabin    | 687           | 77.1%     | Drop — too many gaps            |
| Embarked | 2             | 0.2%      | Fill with mode (S)               |

## 5. Target Variable

- **Survived = 0** (Did NOT survive): 549 passengers (61.6%)
- **Survived = 1** (Survived): 342 passengers (38.4%)
- Dataset is slightly imbalanced (more deaths than survivors — accurate historically)

## 6. Which Features Are Useful

| Feature        | Why Useful                                                 |
| -------------- | ---------------------------------------------------------- |
| Pclass         | Strong class/wealth proxy. Correlation = -0.34             |
| Sex            | Strongest predictor. Female survival = 74%, Male = 19%     |
| Age            | Children had priority. Slight negative correlation         |
| SibSp          | Family structure affects survival coordination             |
| Parch          | Same as SibSp                                              |
| Fare           | Wealth/location proxy. Higher fare = better cabin location |
| Embarked       | Port demographics differ (Cherbourg = wealthier)           |
| Name (→Title) | Extract title to get age group + gender + social status    |
| FamilySize     | Engineered: SibSp + Parch + 1                              |
| IsAlone        | Engineered: alone vs. with family                          |
| FareGroup      | Engineered: fare divided into quartile groups              |

## 7. Which Features Are Dropped and Why

| Feature     | Reason Dropped                                                       |
| ----------- | -------------------------------------------------------------------- |
| PassengerId | Just a sequential row number. Zero relationship with survival        |
| Name        | After extracting Title, the full name is useless (unique per person) |
| Ticket      | Random alphanumeric code with no survival pattern                    |
| Cabin       | 77% missing — too unreliable to use                                 |

---

# PART 3 — EDA EXPLANATIONS

## Survival Distribution

549 passengers died (61.6%) and 342 survived (38.4%). The Titanic's overall survival rate was about 38%. The dataset accurately reflects the real disaster statistics.

## Survival by Gender

Women survived at ~74% rate while men survived at only ~19%. This is the strongest single predictor of survival. The "Women and Children First" maritime evacuation protocol was followed during the Titanic sinking.

## Survival by Passenger Class

1st class passengers had the highest survival rate (~63%). 3rd class had the lowest (~24%). Two reasons: (1) 1st class cabins were on upper decks, closer to lifeboats. (2) Social class privilege meant 1st class passengers were evacuated first.

## Survival by Age Group

Children had slightly higher survival rates due to the "Women and Children First" rule. Senior passengers had lower survival rates — likely unable to move quickly to lifeboats. Young Adults made up the largest group.

## Correlation Heatmap Key Findings

- Sex_num → Survived: +0.54 (strongest — female = much higher survival)
- Pclass → Survived: -0.34 (1st class = higher survival; class 1 is the lower number)
- Fare → Survived: +0.26 (higher fare = higher survival)
- Age → Survived: -0.08 (slight negative — older = slightly lower)

---

# PART 4 — PREPROCESSING EXPLANATIONS

## Missing Age — Why Group-wise Median?

Instead of filling all missing ages with the overall median (29), we fill by Title group:

- Master (young boys) → median age ~4
- Miss → median age ~22
- Mr → median age ~30
- Mrs → median age ~36
- Rare → median age ~45

This is more realistic than a single number for everyone.

## Missing Embarked — Why Mode?

Only 2 values missing. Mode = 'S' (Southampton) — the most common port with 644 passengers. Filling 2 values with the most common is a safe, minimal-impact strategy.

## Feature Engineering

**Title:** Extracted from Name using regex `r' ([A-Za-z]+)\.'`. Grouped rare titles (Dr, Rev, Sir, Countess) into 'Rare'. This captures demographic information better than raw name.

**FamilySize:** SibSp + Parch + 1. Captures the full family footprint including the passenger themselves.

**IsAlone:** 1 if FamilySize==1, else 0. Simple binary signal — solo travelers survived less.

**FareGroup:** Divides Fare into 4 equal-count groups (quartiles). Reduces impact of Fare outliers (one passenger paid 512 — a huge outlier that could bias models).

## Encoding — Why Numbers?

Machine Learning algorithms are fundamentally mathematical. They compute distances, multiply weights, and find patterns using arithmetic. Text strings cannot be multiplied or averaged. So we convert:

- Sex: female→0, male→1
- Embarked: C→0, Q→1, S→2
- Title: Master→0, Miss→1, Mr→2, Mrs→3, Rare→4

## Scaling — StandardScaler

Transforms each feature to mean=0, std=1 using: `z = (x - mean) / std`

Before scaling:

- Fare: 0 to 512
- IsAlone: 0 or 1

After scaling, both have comparable ranges and neither dominates the model.

---

# PART 5 — FEATURE IMPORTANCE (Actual Results From Your Dataset)

From Random Forest analysis, here is the actual importance ranking:

| Rank | Feature    | Importance | Meaning                                                     |
| ---- | ---------- | ---------- | ----------------------------------------------------------- |
| 1    | Sex        | 24.4%      | #1 predictor — gender is the most powerful survival signal |
| 2    | Fare       | 18.4%      | Wealth/location proxy                                       |
| 3    | Title      | 15.2%      | Captures gender + age + status combined                     |
| 4    | Age        | 12.7%      | Children/elderly had different outcomes                     |
| 5    | Pclass     | 8.9%       | Class affects cabin location and priority                   |
| 6    | FareGroup  | 5.6%       | Grouped fare categories                                     |
| 7    | FamilySize | 5.2%       | Family presence                                             |
| 8    | SibSp      | 3.5%       | Sibling/spouse count                                        |
| 9    | Embarked   | 2.8%       | Port demographics                                           |
| 10   | Parch      | 2.0%       | Parent/child count                                          |
| 11   | IsAlone    | 1.2%       | Binary travel status                                        |

**Key insight:** Sex + Fare + Title alone explain 58% of survival patterns.

---

# PART 6 — MODEL RESULTS (Actual from Your Dataset)

| Model               | Accuracy | Precision | Recall | F1 Score                 |
| ------------------- | -------- | --------- | ------ | ------------------------ |
| Logistic Regression | 81.56%   | 0.7812    | 0.7246 | **0.7519** ← BEST |
| Decision Tree       | 75.42%   | 0.7193    | 0.5942 | 0.6508                   |
| Random Forest       | 81.01%   | 0.7869    | 0.6957 | 0.7385                   |

**Best Model: Logistic Regression** (highest F1 = 0.7519)

This is a real-world result — Logistic Regression sometimes outperforms complex models on structured, not-too-large datasets because the relationship between features and survival is approximately linear.

---

# PART 7 — COMPLETE LINE-BY-LINE EXPLANATION

## Block 1: Importing Libraries

Every Python project starts with importing libraries. Libraries are pre-written code created by experts that we can reuse.

- `pandas` → loads CSV files into tables (DataFrames)
- `numpy` → fast mathematical operations (arrays, sqrt, where)
- `matplotlib.pyplot` → draws graphs and charts
- `seaborn` → beautiful statistical visualizations
- `sklearn.model_selection.train_test_split` → splits data into train/test
- `sklearn.preprocessing.LabelEncoder` → text → numbers
- `sklearn.preprocessing.StandardScaler` → scales features
- `sklearn.linear_model.LogisticRegression` → Model 1
- `sklearn.tree.DecisionTreeClassifier` → Model 2
- `sklearn.ensemble.RandomForestClassifier` → Model 3
- `sklearn.metrics.*` → evaluation functions (accuracy, precision, etc.)
- `joblib` → save/load models as .pkl files
- `os` → create folders on disk
- `warnings` → hide unnecessary warning messages

## Block 2: Loading the Dataset

```python
df = pd.read_csv("train.csv")
```

`pd.read_csv()` opens the CSV file and creates a DataFrame. Think of a DataFrame like an Excel table in Python. Every row is one passenger, every column is one piece of information about them.

## Block 3: EDA — Creating Graphs

We create 5 graphs to visually understand the data:

1. **survival_distribution.png** — How many survived vs. died? Answer: 342 vs. 549.
2. **survival_by_gender.png** — Female survival = 74%, male = 19%.
3. **survival_by_class.png** — 1st class survived most, 3rd class survived least.
4. **survival_by_age_group.png** — Children had higher survival than adults.
5. **correlation_heatmap.png** — Shows which features relate to survival.

Each graph is saved with `plt.savefig()` and the figure is closed with `plt.close()` to free memory.

## Block 4: Feature Engineering

We create 4 new features from existing ones:

**Title** — Extracted from the Name column using a regex pattern. The title (Mr, Mrs, Miss, Master) tells us gender AND approximate age. This is more information per column than keeping the raw name.

**FamilySize** — SibSp + Parch + 1. Combines two separate columns into one meaningful total. A person with SibSp=2 and Parch=1 has FamilySize=4.

**IsAlone** — 1 if FamilySize=1 (no family aboard), 0 otherwise. A simple binary version of FamilySize that some models find easier to use.

**FareGroup** — Divides the Fare column into 4 quartile groups (0=cheapest, 3=most expensive). This converts a continuous number into a discrete category, reducing the effect of extreme outliers like the passenger who paid 512.

## Block 5: Handling Missing Values

**Age (177 missing):** We use `groupby('Title')['Age'].transform('median')`. This finds the median age for each title group and fills missing values with the group's median — much smarter than using one global average.

**Embarked (2 missing):** `df['Embarked'].mode()[0]` finds the most common value ('S') and fills both missing spots.

**Cabin (687 missing):** Too many gaps. We simply drop this column.

## Block 6: Encoding Categorical Variables

Machine Learning needs numbers. We use `LabelEncoder` to convert:

- female → 0, male → 1
- C → 0, Q → 1, S → 2
- Master → 0, Miss → 1, Mr → 2, Mrs → 3, Rare → 4

## Block 7: Feature Selection

We keep 11 features: Pclass, Sex, Age, SibSp, Parch, Fare, Embarked, Title, FamilySize, IsAlone, FareGroup.

We drop: PassengerId (row number), Name (already extracted Title), Ticket (random codes), Cabin (77% missing).

`X = data[feature_columns]` = input features (what the model learns from)
`y = data['Survived']` = target (what the model predicts)

## Block 8: Train-Test Split

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
```

- 80% of data (712 rows) → training set (model learns from this)
- 20% of data (179 rows) → testing set (we evaluate the model on this)
- `random_state=42` → same split every run (reproducibility)
- `stratify=y` → both sets have same 38/62 survival ratio

## Block 9: Feature Scaling

```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

- `.fit_transform()` on training data: learns mean/std AND scales
- `.transform()` on test data: uses the SAME mean/std from training (no data leakage)

After scaling, every feature has mean=0 and std=1. No single feature dominates.

## Block 10: Training 3 Models

**Logistic Regression:** Finds a mathematical line/plane that separates survivors from non-survivors. Uses probabilities. Simple and fast.

**Decision Tree:** Builds a flowchart of YES/NO questions. `max_depth=5` prevents memorizing training data. Easy to explain visually.

**Random Forest:** Builds 200 Decision Trees, each on a random sample. Final answer = majority vote of all 200 trees. Reduces errors from any single tree.

## Block 11: Evaluation

For each model we calculate:

- **Accuracy:** % of correct predictions
- **Precision:** Of predicted survivors, how many actually survived?
- **Recall:** Of actual survivors, how many did we catch?
- **F1 Score:** Balance of precision and recall
- **Confusion Matrix:** 2×2 table of TP, TN, FP, FN
- **Classification Report:** Full table per class

## Block 12: Best Model Selection

```python
best_model_info = max(results, key=lambda r: r['f1'])
```

We use F1 Score as the selection criterion because it balances precision and recall. A model that predicts "everyone survived" would get 38% accuracy — F1 catches this.

## Block 13: Feature Importance

Random Forest stores `feature_importances_` — how much each feature contributed to the model's decisions. Sex (24.4%) and Fare (18.4%) are most important.

## Block 14: Saving the Model

```python
joblib.dump(best_model, "best_titanic_model.pkl")
joblib.dump(scaler, "scaler.pkl")
```

Saves the trained model and scaler to disk. Loading later:

```python
model = joblib.load("best_titanic_model.pkl")
scaler = joblib.load("scaler.pkl")
```

---

# PART 8 — 30 INTERVIEW QUESTIONS & ANSWERS

---

**Q1. What is the Titanic dataset and what does it contain?**

A: The Titanic dataset contains information about 891 passengers who were aboard the Titanic ship in 1912. It has 12 columns including passenger class (Pclass), name, gender (Sex), age (Age), number of family members (SibSp, Parch), ticket price (Fare), cabin number, and port of embarkation (Embarked). The target column is 'Survived' — 0 means the passenger died, 1 means they survived. We use the other columns to predict this target.

---

**Q2. What is Exploratory Data Analysis (EDA)?**

A: EDA means visually and statistically examining your dataset before building any model. We do EDA to understand the shape of the data, find missing values, see distributions, spot patterns, and understand relationships between features. In our project, we created 5 graphs: survival distribution, survival by gender, survival by class, survival by age group, and a correlation heatmap. EDA helps us make informed decisions about preprocessing and feature selection.

---

**Q3. What are missing values and how did you handle them in this project?**

A: Missing values are cells in the dataset where data is absent — shown as NaN (Not a Number). In our dataset: Age had 177 missing values (~20%), Cabin had 687 (~77%), and Embarked had 2. We handled them differently based on the amount missing. For Age, we filled missing values with the median age of the same Title group (smarter than using one overall median). For Embarked, we filled with the mode — 'S' (Southampton) — because only 2 values were missing. For Cabin, we dropped the entire column because 77% was missing — too unreliable to use.

---

**Q4. What is Feature Engineering? What new features did you create?**

A: Feature engineering means creating new, more informative columns from existing ones. We created 4 new features. First, Title — extracted from the Name column using a regular expression. The title (Mr, Mrs, Miss, Master) captures gender and age group better than the full name. Second, FamilySize = SibSp + Parch + 1, representing the total family size including the passenger. Third, IsAlone — 1 if the passenger traveled alone, 0 if they had family. Fourth, FareGroup — Fare divided into 4 quartile categories to reduce the effect of extreme outliers.

---

**Q5. What is LabelEncoder and why was it used?**

A: LabelEncoder is a Scikit-Learn preprocessing tool that converts text (categorical) values into numbers. Machine Learning algorithms can only work with numbers — they cannot understand text like "male" or "female." LabelEncoder finds all unique values in a column, sorts them alphabetically, and assigns 0, 1, 2, etc. In our project: Sex was encoded as female=0, male=1. Embarked became C=0, Q=1, S=2. Title became Master=0, Miss=1, Mr=2, Mrs=3, Rare=4.

---

**Q6. What is the difference between pd.cut() and pd.qcut()?**

A: Both divide a continuous column into groups, but they work differently. `pd.cut()` creates bins of **equal width** — for example, 0–20, 20–40, 40–60, 60–80. Some bins might have very few data points. `pd.qcut()` creates bins with **equal numbers of data points** (quantiles). We used `pd.qcut()` for FareGroup with q=4 to create 4 groups each containing approximately 223 passengers. This ensures balanced representation in each group.

---

**Q7. What is Train-Test Split and why is it necessary?**

A: Train-Test Split divides our dataset into two parts: one for training the model and one for testing it. We used 80% for training (712 samples) and 20% for testing (179 samples). It is necessary because if we test the model on the same data it was trained on, the model simply memorizes the answers — like giving a student the exam questions and answers in advance. This is called overfitting. Testing on unseen data shows us how well the model truly generalizes to new passengers it has never seen before.

---

**Q8. What is random_state in train_test_split? What happens without it?**

A: `random_state` is a seed value for Python's random number generator. Before splitting, the data is randomly shuffled. If we don't set random_state, the shuffle is different every time we run the code — so the model's accuracy changes on every run, making results unreproducible. Setting `random_state=42` (or any fixed number) means the same shuffle, same split, and same accuracy score every single run. 42 is a popular convention (from "The Hitchhiker's Guide to the Galaxy") but any integer works.

---

**Q9. What is stratify in train_test_split?**

A: `stratify=y` ensures that the proportion of classes (survived vs. not survived) is the same in both the training and testing sets as in the original dataset. Our dataset is 38.4% survivors and 61.6% non-survivors. Without stratify, random splitting might accidentally put most survivors in the training set and very few in the test set, making evaluation unreliable. With `stratify=y`, both sets have approximately the same 38/62 ratio.

---

**Q10. What is StandardScaler? When should we use it?**

A: StandardScaler is a Scikit-Learn preprocessing tool that standardizes features by removing the mean and scaling to unit variance. The formula is: `z = (x - mean) / standard_deviation`. After scaling, each feature has mean=0 and standard deviation=1. We should use it for algorithms sensitive to feature scale — like Logistic Regression, SVM, and K-Nearest Neighbors. In our project, Fare ranged from 0 to 512 while IsAlone was only 0 or 1. Without scaling, Fare would unfairly dominate the model's learning.

---

**Q11. Why do we fit the scaler on training data but only transform the test data?**

A: We fit (learn mean and std) ONLY on training data because test data represents unseen, real-world data. If we fit on test data too, we'd be using information from the test set to preprocess — this is called data leakage. Data leakage artificially inflates accuracy scores because the model indirectly "sees" test data during preprocessing. The rule is: fit on train, transform both train and test using the train statistics.

---

**Q12. Explain Logistic Regression in simple terms.**

A: Logistic Regression is a classification algorithm that predicts the probability of belonging to a class (0 or 1). Despite having "Regression" in its name, it is used for classification. It learns a mathematical equation: `P(survived) = sigmoid(w1×Pclass + w2×Sex + w3×Age + ...)` where sigmoid() is a function that converts any number into a probability between 0 and 1. If the probability ≥ 0.5, it predicts 1 (survived); otherwise 0 (died). Training means finding the best weights (w1, w2, w3...) that fit the training data.

---

**Q13. Explain Decision Tree Classifier in simple terms.**

A: A Decision Tree learns by asking YES/NO questions about features, like a flowchart. Example: "Is Sex female?" → Yes → "Is Pclass = 1?" → Yes → "Survived." It starts with the most powerful question at the root and builds downward. Each internal node is a question, each leaf is a prediction. The tree learns which questions best separate survivors from non-survivors from the training data. Without limits, it would memorize every training example (overfitting). We used `max_depth=5` to prevent this.

---

**Q14. Explain Random Forest in simple terms.**

A: Random Forest is an ensemble method — it builds many Decision Trees (200 in our project) and combines their predictions. Each tree is trained on a random subset of the data (bagging) and at each split, only a random subset of features is considered. For prediction, all 200 trees vote — the majority wins. Individual trees can be wrong, but 200 diverse trees voting together are much more reliable. It's like asking 200 experts instead of 1 — the collective wisdom is better than any single expert.

---

**Q15. What is Accuracy and what is its limitation?**

A: Accuracy = (Correct Predictions) / (Total Predictions). In our case, if the model correctly predicts 146 out of 179 passengers, accuracy = 81.56%. The limitation is with imbalanced datasets. Imagine a dataset with 95% non-survivors. A model that predicts "nobody survived" for everyone would get 95% accuracy while being completely useless for identifying actual survivors. That's why we also use Precision, Recall, and F1 Score.

---

**Q16. What is Precision?**

A: Precision = True Positives / (True Positives + False Positives). It answers: "Of all the passengers the model predicted as 'survived', what percentage actually survived?" High precision means the model makes very few false alarms — when it says someone survived, it's usually right. In our Logistic Regression: Precision = 0.78, meaning 78% of predicted survivors actually survived.

---

**Q17. What is Recall?**

A: Recall = True Positives / (True Positives + False Negatives). It answers: "Of all passengers who actually survived, what percentage did the model correctly identify?" High recall means the model catches most actual survivors and misses few. In our Logistic Regression: Recall = 0.72, meaning it correctly identified 72% of actual survivors.

---

**Q18. What is F1 Score? Why is it important?**

A: F1 Score is the harmonic mean of Precision and Recall: `F1 = 2 × (Precision × Recall) / (Precision + Recall)`. It ranges from 0 to 1 (higher is better). F1 is important because it balances both metrics. A model could have high precision but low recall (conservative — rarely says "survived" so when it does, it's usually right, but it misses many survivors). Or high recall but low precision (liberal — says everyone survived, catches all, but many wrong). F1 penalizes extreme imbalances between precision and recall.

---

**Q19. What is a Confusion Matrix? Explain each cell.**

A: A Confusion Matrix is a 2×2 table showing all four types of predictions:

```
              Predicted 0    Predicted 1
Actual 0:        TN              FP
Actual 1:        FN              TP
```

- **TN (True Negative):** Model said "died" and passenger actually died. Correct!
- **TP (True Positive):** Model said "survived" and passenger actually survived. Correct!
- **FP (False Positive):** Model said "survived" but passenger actually died. Wrong!
- **FN (False Negative):** Model said "died" but passenger actually survived. Wrong!

In our Logistic Regression: TN=96, TP=50, FP=14, FN=19.

---

**Q20. What is Classification Report?**

A: Classification Report is a Scikit-Learn function that prints precision, recall, and F1 score for each class separately, plus overall accuracy. It shows how well the model performs for class 0 (Died) and class 1 (Survived) individually. This is important because a model might be very good at predicting deaths but poor at predicting survivals. Our Logistic Regression: Precision=0.83 for Died, Precision=0.78 for Survived.

---

**Q21. Why did you choose F1 Score to compare models instead of Accuracy?**

A: Because our dataset is imbalanced — 61.6% non-survivors vs 38.4% survivors. Accuracy can be misleading here. A model predicting "everyone died" would get 61.6% accuracy but would be useless. F1 Score considers both Precision and Recall, making it a more honest metric for imbalanced binary classification problems like ours.

---

**Q22. What is Feature Importance in Random Forest?**

A: Feature Importance in Random Forest measures how much each feature contributed to making correct predictions. Random Forest tracks, for every split in every tree, how much "impurity" (mixing of classes) was reduced. Features that create purer splits more often get higher importance scores. Scores are normalized to sum to 1.0 (100%). In our project: Sex was most important (24.4%), followed by Fare (18.4%) and Title (15.2%).

---

**Q23. What is a .pkl file? What does it contain?**

A: .pkl stands for "pickle" — Python's serialization format. Serialization means converting a Python object (like a trained model or scaler) into a stream of bytes that can be saved to disk. A .pkl file contains the complete internal state of the object — for a Random Forest, this includes all 200 trees, their splits, leaf values, and learned parameters. We use `joblib.dump()` to save and `joblib.load()` to restore the exact same object from the file.

---

**Q24. Why do we save the model as a .pkl file?**

A: Training a model takes time and computational resources. Once trained, we save it so: (1) We can make predictions anytime without retraining. (2) We can deploy it in a web application or API. (3) We can share it with teammates or clients. (4) The exact same model is preserved — same weights, same parameters. Without saving, we would need to retrain every time we restart Python, wasting time and potentially getting slightly different results.

---

**Q25. Why did you also save the scaler.pkl?**

A: The StandardScaler learned the mean and standard deviation of each feature from the training data. When we deploy the model and receive new passenger data, we must scale it using the EXACT SAME mean and std values from training. If we create a new scaler and fit it on new data, the scaling will be different — the model will receive different input values than it was trained on and make wrong predictions. Saving scaler.pkl ensures consistent preprocessing between training and deployment.

---

**Q26. What is Overfitting?**

A: Overfitting happens when a model learns the training data TOO well — including its noise and random patterns — instead of learning the true underlying patterns. An overfit model performs excellently on training data but poorly on new, unseen data. It's like a student who memorizes every past exam question word-for-word but cannot solve any problem in a different form. In our project, we prevent overfitting in Decision Tree with `max_depth=5` and in Random Forest with `max_features='sqrt'` and `min_samples_leaf=2`.

---

**Q27. Why is Logistic Regression the best model in this project?**

A: Our actual results show Logistic Regression achieved the highest F1 Score (0.7519) compared to Decision Tree (0.6508) and Random Forest (0.7385). Logistic Regression performs surprisingly well on structured datasets where the relationship between features and target is approximately linear. The Titanic survival is heavily dominated by a few strong features (Sex, Pclass, Fare) with roughly linear separability — exactly where Logistic Regression excels. Random Forest sometimes overfits on small datasets (891 rows), explaining why LR wins here.

---

**Q28. What is the difference between fit(), transform(), and fit_transform()?**

A: These are three methods on preprocessing objects like StandardScaler and LabelEncoder. `fit()` = learns parameters from data (for scaler: learns mean and std of each column). `transform()` = applies the transformation using already-learned parameters. `fit_transform()` = does both in one step (fit then transform). We use `fit_transform()` on training data and `transform()` on test data. If we used `fit_transform()` on test data, it would learn new parameters from test data — causing data leakage.

---

**Q29. What is the "Women and Children First" rule and how does it explain our results?**

A: "Women and Children First" (also called Birkenhead Drill) is a maritime evacuation protocol where women and children are given priority access to lifeboats. Historical records confirm this was followed during the Titanic disaster. This explains our key EDA findings: Female passengers survived at 74% vs. 19% for males. Children (under 12) had higher survival rates than adults. Sex became the #1 most important feature in our Random Forest model (24.4% importance). This is why Sex encoding is critical for our model.

---

**Q30. If you had to deploy this model, how would you use the saved .pkl files?**

A: To deploy the model, I would write a prediction script that: (1) Loads the saved model: `model = joblib.load('best_titanic_model.pkl')`. (2) Loads the saved scaler: `scaler = joblib.load('scaler.pkl')`. (3) Accepts new passenger data as input (same 11 features we trained on). (4) Applies the same preprocessing (encoding, feature engineering). (5) Scales the data using the loaded scaler: `new_data_scaled = scaler.transform(new_data)`. (6) Makes prediction: `result = model.predict(new_data_scaled)`. (7) Returns 0 (did not survive) or 1 (survived). This could be wrapped in a Flask web API so anyone can submit passenger details and get a survival prediction.

---

# PROJECT FILES SUMMARY

```
titanic_outputs/
│
├── survival_distribution.png     ← EDA: Overall survival count
├── survival_by_gender.png        ← EDA: Gender vs survival
├── survival_by_class.png         ← EDA: Class vs survival
├── survival_by_age_group.png     ← EDA: Age group vs survival
├── correlation_heatmap.png       ← EDA: Feature correlations
├── model_accuracy_comparison.png ← Comparison of all 3 models
├── feature_importance.png        ← Random Forest feature ranking
├── best_titanic_model.pkl        ← Saved best model (Logistic Regression)
└── scaler.pkl                    ← Saved StandardScaler

model.py                          ← Complete ML pipeline (this file)
```

---

*Cognetix Machine Learning Internship — Titanic Survival Prediction Project*
