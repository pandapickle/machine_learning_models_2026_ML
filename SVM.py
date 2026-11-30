import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, ConfusionMatrixDisplay
)

np.random.seed(42)

n_students = 150

cgpa = np.round(np.random.uniform(5.0, 10.0, n_students), 2)
iq = np.random.randint(70, 140, n_students)
aptitude = np.random.randint(40, 100, n_students)
tech_skill = np.random.randint(30, 100, n_students)
comm_skill = np.random.randint(30, 100, n_students)

placement_score = (cgpa * 5) + (iq * 0.4) + (aptitude * 0.3) + (tech_skill * 0.6) + (comm_skill * 0.4) + np.random.normal(0, 10, n_students)
placed = (placement_score > np.median(placement_score)).astype(int)

df = pd.DataFrame({
    'CGPA': cgpa,
    'IQ_Score': iq,
    'Aptitude_Score': aptitude,
    'Technical_Skill': tech_skill,
    'Communication_Skill': comm_skill,
    'Placed': placed
})

print("--- Dataset Info ---")
print(f"Dataset shape: {df.shape}")
print("\nMissing values per column:\n", df.isnull().sum())
print(f"\nDuplicate records: {df.duplicated().sum()}")

X = df.drop('Placed', axis=1)
y = df['Placed']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nTraining set: {X_train.shape[0]} records")
print(f"Testing set:  {X_test.shape[0]} records")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

kernels = ['linear', 'poly', 'rbf', 'sigmoid']
results = []
models = {}

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()

for i, kernel in enumerate(kernels):
    print(f"\n{'='*40}")
    print(f"--- SVM with {kernel.upper()} Kernel ---")
    print(f"{'='*40}")

    model = SVC(kernel=kernel, random_state=42)
    model.fit(X_train_scaled, y_train)
    models[kernel] = model

    y_pred = model.predict(X_test_scaled)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    results.append({
        'Kernel': kernel.capitalize(),
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1-Score': f1
    })

    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Not Placed', 'Placed'])
    disp.plot(ax=axes[i], cmap='Blues', colorbar=False)
    axes[i].set_title(f'SVM {kernel.capitalize()} Kernel')

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0, target_names=['Not Placed', 'Placed']))

fig.suptitle('Confusion Matrices for SVM Kernels', fontsize=16)
plt.tight_layout()
plt.show()

results_df = pd.DataFrame(results)
print("\n--- Final Model Comparison ---")
print(results_df.to_string(index=False))

best_row = results_df.loc[results_df['Accuracy'].idxmax()]
best_kernel = best_row['Kernel'].lower()
print(f"\n🏆 Best Performing Kernel: {best_kernel.upper()} (Accuracy: {best_row['Accuracy']:.4f})")

print(f"\n--- Predictions for 5 New Students using {best_kernel.upper()} Kernel ---")

new_students = pd.DataFrame({
    'CGPA': np.round(np.random.uniform(5.0, 10.0, 5), 2),
    'IQ_Score': np.random.randint(70, 140, 5),
    'Aptitude_Score': np.random.randint(40, 100, 5),
    'Technical_Skill': np.random.randint(30, 100, 5),
    'Communication_Skill': np.random.randint(30, 100, 5)
})

new_students_scaled = scaler.transform(new_students)

best_model = models[best_kernel]

new_predictions = best_model.predict(new_students_scaled)

new_students['Status'] = ['Placed' if p == 1 else 'Not Placed' for p in new_predictions]
print(new_students)