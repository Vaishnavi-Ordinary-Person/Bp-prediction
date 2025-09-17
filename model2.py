# loan_model.py
from sklearn.tree import DecisionTreeClassifier
import numpy as np
import joblib

# Sample training data
# Features: [Age, Income (in $1000), Loan Amount (in $1000), Credit Score]
X = np.array([
    [25, 40, 10, 650],
    [30, 60, 20, 700],
    [35, 80, 25, 720],
    [40, 100, 30, 750],
    [28, 20, 15, 580],
    [50, 120, 40, 800],
    [45, 85, 35, 720],
    [29, 25, 10, 600],
])

# Labels: 1 = Approved, 0 = Rejected
y = np.array([1, 1, 1, 1, 0, 1, 1, 0])

# Train Decision Tree
model = DecisionTreeClassifier(random_state=0)
model.fit(X, y)

# Save model
joblib.dump(model, "loan_model.pkl")
print("✅ Loan model trained and saved as loan_model.pkl")
