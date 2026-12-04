import joblib
import pandas as pd
from sklearn.inspection import permutation_importance

model = joblib.load(r"C:\Documents\UBM\Sem7\PEMROGRAMAN WEB FRAMEWORK (PYTHON)\UAS\medisense\vision_ai_model.joblib")
clf = model.named_steps["clf"]
print("Iterations run:", getattr(clf, "n_iter_", None))
print("Feature names in:", getattr(model, "feature_names_in_", None))

# Optional: check permutation importance if you have the CSV
df = pd.read_csv(r"C:\Documents\UBM\Sem7\PEMROGRAMAN WEB FRAMEWORK (PYTHON)\UAS\medisense\model_training\clinical_vision_dataset.csv")
X = df.drop(columns=["target"])
y = df["target"]
r = permutation_importance(model, X, y, n_repeats=10, random_state=42)
for col, imp in zip(X.columns, r.importances_mean):
    print(f"{col}: {imp:.4f}")

from sklearn.metrics import accuracy_score, classification_report

print("Iterations run:", getattr(clf, "n_iter_", None))
print("Target counts:\n", y.value_counts(dropna=False))
print("Group means:\n", df.groupby("target").mean(numeric_only=True).T)

preds = model.predict(X)
print("Accuracy on CSV:", accuracy_score(y, preds))
print(classification_report(y, preds, zero_division=0))