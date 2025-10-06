# Step 3: Generate Mock HR Dataset
import numpy as np
import pandas as pd

# For reproducible results
np.random.seed(42)

# Number of employees
n = 3000

# Creating synthetic HR data
data = pd.DataFrame({
    'EmployeeID': range(1, n+1),
    'Department': np.random.choice(['HR', 'IT', 'Sales', 'Finance'], n),
    'Tenure': np.random.randint(1, 11, n),  # 1 to 10 years
    'PerformanceRating': np.random.choice(['Low', 'Medium', 'High'], n),
    'Salary': np.random.randint(30000, 100001, n),  # 30k to 100k
    'Age': np.random.randint(22, 60, n),
    'Attrition': np.random.choice(['Yes', 'No'], n, p=[0.15, 0.85])  # 15% attrition
})


# Step 4: Encode Categorical Columns
from sklearn.preprocessing import LabelEncoder

# Initialize LabelEncoder
le = LabelEncoder()

# Encode 'Department' and 'PerformanceRating'
data['Department'] = le.fit_transform(data['Department'])
data['PerformanceRating'] = le.fit_transform(data['PerformanceRating'])

# Encode 'Attrition' (Yes=1, No=0)
data['Attrition'] = le.fit_transform(data['Attrition'])

# Check the first 5 rows after encoding
#print(data.head())

# Step 5: Split Data into Training and Testing
from sklearn.model_selection import train_test_split

# Features (independent variables)
X = data[['Department', 'Tenure', 'PerformanceRating', 'Salary', 'Age']]

# Target variable (dependent)
y = data['Attrition']

# Split data: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Check shapes
"""
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

"""

# Step 6: Train Machine Learning Models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1️⃣ Logistic Regression
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

# 2️⃣ Decision Tree
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)

# 3️⃣ Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

# Function to evaluate models
def evaluate_model(y_true, y_pred, model_name):
    print(f"\n=== {model_name} ===")
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))
    print("Classification Report:\n", classification_report(y_true, y_pred))

# Evaluate all models
evaluate_model(y_test, y_pred_lr, "Logistic Regression")
evaluate_model(y_test, y_pred_dt, "Decision Tree")
evaluate_model(y_test, y_pred_rf, "Random Forest")


# Step 7: Feature Importance (Random Forest)
import matplotlib.pyplot as plt
import seaborn as sns

feat_importance = pd.Series(rf.feature_importances_, index=X.columns)
feat_importance = feat_importance.sort_values(ascending=True)

# Horizontal bar plot
plt.figure(figsize=(8,5))
feat_importance.plot(kind='barh', color='skyblue')
plt.title("Feature Importance (Random Forest)")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.show()
