import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Create images folder automatically
os.makedirs("images", exist_ok=True)

# ==========================
# Load Dataset
# ==========================

df = pd.read_csv("data/bank.csv", sep=";")

print("Dataset Loaded Successfully\n")
print(df.head())

# ==========================
# Convert Categorical Data
# ==========================

df = pd.get_dummies(df, drop_first=True)

print("\nDataset After Encoding:")
print(df.head())

# ==========================
# Features and Target
# ==========================

X = df.drop("y_yes", axis=1)
y = df["y_yes"]

# ==========================
# Train-Test Split
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================
# Train Decision Tree Model
# ==========================

model = DecisionTreeClassifier(
    max_depth=5,
    random_state=42
)

model.fit(X_train, y_train)

# ==========================
# Predictions
# ==========================

y_pred = model.predict(X_test)

# ==========================
# Accuracy
# ==========================

accuracy = accuracy_score(y_test, y_pred)

print("\n================================")
print(f"Accuracy: {accuracy:.4f}")
print("================================")

# ==========================
# Classification Report
# ==========================

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# ==========================
# Confusion Matrix
# ==========================

plt.figure(figsize=(7, 5))

sns.heatmap(
    confusion_matrix(y_test, y_pred),
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()

plt.savefig(
    "images/confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ==========================
# Decision Tree Visualization
# ==========================

plt.figure(figsize=(25, 12))

plot_tree(
    model,
    feature_names=X.columns,
    class_names=["No", "Yes"],
    filled=True,
    rounded=True,
    fontsize=8
)

plt.title("Decision Tree Classifier")

plt.savefig(
    "images/decision_tree.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ==========================
# Feature Importance
# ==========================

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=importance.head(10),
    x="Importance",
    y="Feature",
    palette="viridis"
)

plt.title("Top 10 Important Features")
plt.xlabel("Importance Score")
plt.ylabel("Features")

plt.tight_layout()

plt.savefig(
    "images/feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ==========================
# Completion Message
# ==========================

print("\nProject Completed Successfully!")
print("\nGenerated Files:")
print("1. confusion_matrix.png")
print("2. decision_tree.png")
print("3. feature_importance.png")