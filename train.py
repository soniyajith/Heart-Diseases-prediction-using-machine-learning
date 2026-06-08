import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

# Create static directory for plots if it doesn't exist
if not os.path.exists('static'):
    os.makedirs('static')

print("--- Step 1: Loading Dataset ---")
# Load the dataset
df = pd.read_csv('heart.csv')

print("--- Step 2: Data Cleaning & Handling Missing Values ---")
# Check for missing values and fill them if any exist (Forward fill for simplicity)
if df.isnull().sum().sum() > 0:
    df.fillna(method='ffill', inplace=True)

print("--- Step 3: Generating Visualizations ---")
# 1. Age Distribution
plt.figure(figsize=(6, 4))
sns.histplot(df['age'], kde=True, color='skyblue')
plt.title('Age Distribution')
plt.tight_layout()
plt.savefig('static/age_dist.png')
plt.close()

# 2. Gender Distribution (0 = Female, 1 = Male)
plt.figure(figsize=(6, 4))
sns.countplot(x='sex', data=df, palette='pastel')
plt.title('Gender Distribution (0=Female, 1=Male)')
plt.tight_layout()
plt.savefig('static/gender_dist.png')
plt.close()

# 3. Heart Disease Distribution
plt.figure(figsize=(6, 4))
sns.countplot(x='target', data=df, palette='Set2')
plt.title('Heart Disease Distribution (0=No, 1=Yes)')
plt.tight_layout()
plt.savefig('static/target_dist.png')
plt.close()

# 4. Correlation Heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.savefig('static/correlation_map.png')
plt.close()

print("--- Step 4: Feature Scaling & Data Splitting ---")
# Split features and target
X = df.drop(columns='target')
y = df['target']

# Split into Training and Testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Feature Scaling (Crucial for Logistic Regression)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("--- Step 5: Training and Comparing Models ---")
models = {
    "Logistic Regression": LogisticRegression(),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42)
}

best_model = None
best_accuracy = 0
model_perf = {}

for name, model in models.items():
    # Fit model based on scaling requirements
    if name == "Logistic Regression":
        model.fit(X_train_scaled, y_train)
        predictions = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        
    acc = accuracy_score(y_test, predictions)
    model_perf[name] = acc
    print(f"{name} Accuracy: {acc*100:.2f}%")
    
    # Track the best model
    if acc > best_accuracy:
        best_accuracy = acc
        best_model = model
        best_model_name = name

print(f"\n--> Best Model Chosen: {best_model_name} with {best_accuracy*100:.2f}% accuracy.")

print("--- Step 6: Saving Best Model and Artifacts ---")
# Save the model, the scaler, and the best model's name
model_data = {
    'model': best_model,
    'scaler': scaler,
    'model_name': best_model_name
}
joblib.dump(model_data, 'model.pkl')
print("Model components successfully saved to 'model.pkl'!")