# ===============================
# Employee Attrition Prediction
# ===============================

# Step 1: Import Libraries
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from imblearn.over_sampling import SMOTE

# -------------------------------
# Step 2: Generate Mock HR Dataset
# -------------------------------
np.random.seed(42)
n = 3000  # Number of employees

data = pd.DataFrame({
    'EmployeeID': range(1, n+1),
    'Department': np.random.choice(['HR', 'IT', 'Sales', 'Finance'], n),
    'Tenure': np.random.randint(1, 11, n),
    'PerformanceRating': np.random.choice(['Low', 'Medium', 'High'], n),
    'Salary': np.random.randint(30000, 100001, n),
    'Age': np.random.randint(22, 60, n),
    'Attrition': np.random.choice(['Yes', 'No'], n, p=[0.15, 0.85])
})

# -------------------------------
# Step 3: Encode Categorical Columns
# -------------------------------
le = LabelEncoder()
data['Department'] = le.fit_transform(data['Department'])
data['PerformanceRating'] = le.fit_transform(data['PerformanceRating'])
data['Attrition'] = le.fit_transform(data['Attrition'])  # Yes=1, No=0

# -------------------------------
# Step 4: Split Data into Training and Testing
# -------------------------------
X = data[['Department', 'Tenure', 'PerformanceRating', 'Salary', 'Age']]
y = data['Attrition']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -------------------------------
# Step 5: Handle Class Imbalance using SMOTE
# -------------------------------
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

print("Original y_train distribution:\n", y_train.value_counts())
print("Resampled y_train distribution:\n", y_train_res.value_counts())

# -------------------------------
# Step 6: Train Machine Learning Models
# -------------------------------
# Logistic Regression
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_res, y_train_res)
y_pred_lr = lr.predict(X_test)

# Decision Tree
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train_res, y_train_res)
y_pred_dt = dt.predict(X_test)

# Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train_res, y_train_res)
y_pred_rf = rf.predict(X_test)

# -------------------------------
# Step 7: Evaluate Models
# -------------------------------
def evaluate_model(y_true, y_pred, model_name):
    print(f"\n=== {model_name} ===")
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))
    print("Classification Report:\n", classification_report(y_true, y_pred))

evaluate_model(y_test, y_pred_lr, "Logistic Regression")
evaluate_model(y_test, y_pred_dt, "Decision Tree")
evaluate_model(y_test, y_pred_rf, "Random Forest")

# -------------------------------
# Step 8: Feature Importance (Random Forest)
# -------------------------------
feat_importance = pd.Series(rf.feature_importances_, index=X.columns)
feat_importance = feat_importance.sort_values(ascending=True)

plt.figure(figsize=(8,5))
feat_importance.plot(kind='barh', color='skyblue')
plt.title("Feature Importance (Random Forest)")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.show()

# -------------------------------
# Step 9: Visualizations
# -------------------------------
sns.set(style="whitegrid")

# 1️⃣ Attrition Count
plt.figure(figsize=(6,4))
sns.countplot(x='Attrition', data=data, palette='Set2')
plt.title('Count of Employees by Attrition')
plt.xticks([0,1], ['No', 'Yes'])
plt.show()

# 2️⃣ Department vs Attrition
plt.figure(figsize=(6,4))
sns.countplot(x='Department', hue='Attrition', data=data, palette='Set1')
plt.title('Attrition by Department')
plt.xticks([0,1,2,3], ['Finance', 'HR', 'IT', 'Sales'])
plt.show()

# 3️⃣ Tenure vs Attrition
plt.figure(figsize=(6,4))
sns.histplot(data=data, x='Tenure', hue='Attrition', multiple='stack', palette='Set3', bins=10)
plt.title('Attrition vs Tenure')
plt.show()

# 4️⃣ Salary vs Attrition
plt.figure(figsize=(6,4))
sns.boxplot(x='Attrition', y='Salary', data=data, palette='Set2')
plt.title('Salary Distribution by Attrition')
plt.xticks([0,1], ['No', 'Yes'])
plt.show()

# 5️⃣ Age vs Attrition
plt.figure(figsize=(6,4))
sns.boxplot(x='Attrition', y='Age', data=data, palette='Set2')
plt.title('Age Distribution by Attrition')
plt.xticks([0,1], ['No', 'Yes'])
plt.show()

# -------------------------------
# Step 10: Sample Predictions
# -------------------------------
sample = X_test.head(10).copy()
sample_preds = rf.predict(sample)
sample['Predicted_Attrition'] = np.where(sample_preds==1, 'Yes', 'No')
print("\nSample Predictions:\n", sample)


