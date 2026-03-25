from utils import load_data
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load data
X_train, X_test, y_train, y_test = load_data()

# Create model
model = LogisticRegression(max_iter=1000)

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
acc = accuracy_score(y_test, y_pred)

print("ML Model Accuracy:", acc)
