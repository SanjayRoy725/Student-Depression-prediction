# Student Depression Prediction

I built this project to practice the full machine learning workflow on a real-world style problem: predicting whether a student is likely to be depressed, based on things like age, CGPA, health condition, living situation and relationship status.

## Dataset
Student Depression Detection Dataset from Kaggle (4,464 students, 12 features). No missing values or duplicates. The data file is not in this repo, so please download it from Kaggle: <https://www.kaggle.com/datasets/mkhoirulmustaqim/student-depression-detection-dataset>

## What I did
- Explored the data and checked how each feature relates to depression
- Built one preprocessing pipeline (scaling, ordinal and one-hot encoding) so nothing leaks from test data
- Compared 6 models with 5-fold stratified cross-validation: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, SVM and KNN
- Picked Gradient Boosting and tuned it with RandomizedSearchCV
- Checked the final model on the test set only once

## Results
I focused on recall and F1 rather than accuracy, because missing a depressed student is the costlier mistake.

| Model | CV Recall | CV F1 |
|---|---|---|
| Gradient Boosting | 0.966 | 0.980 |
| Decision Tree | 0.978 | 0.978 |
| Random Forest | 0.954 | 0.972 |
| SVM | 0.935 | 0.953 |
| Logistic Regression | 0.914 | 0.923 |
| KNN | 0.851 | 0.882 |

After tuning, Gradient Boosting reached a CV F1 of 0.988 and a test F1 of 0.989, so it generalizes well.

## Limitations
- One feature (Health_condition) accounts for about 76% of the model's feature importance, so the model leans on it heavily.
- I haven't verified how the dataset was collected, and very high scores can mean the data is unusually clean.
- This is a learning project, not a diagnostic tool. It should never be used for real medical decisions.

## Tools
Python, pandas, NumPy, scikit-learn, matplotlib, seaborn
