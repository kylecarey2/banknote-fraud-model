import sys
import pickle
import pandas as pd
from sklearn import metrics

if len(sys.argv) != 2:
    print("Usage: python predict.py <input.csv>")
    sys.exit(1)


input_file = sys.argv[1]

# load trained model
with open("output/model.pkl", "rb") as f:
    model = pickle.load(f)

# load new data
data = pd.read_csv(input_file)

feature_columns = ["variance", "skewness", "curtosis", "entropy"]

X = data[feature_columns]

# make predictions
predictions = model.predict(X)

results = data.copy()
results["predicted"] = predictions

# save predictions
results.to_csv("predictions.csv", index=False)

print(results)

# if labels are included, evaluate (if we're running extra training/testing data through this)
if "class" in data.columns:
    y_true = data["class"]

    cnf_matrix = metrics.confusion_matrix(y_true, predictions, labels=[0, 1])

    tn, fp, fn, tp = cnf_matrix.ravel()

    accuracy = metrics.accuracy_score(y_true, predictions)
    precision = metrics.precision_score(y_true, predictions)
    recall = metrics.recall_score(y_true, predictions)
    specificity = tn / (tn + fp)
    f1 = metrics.f1_score(y_true, predictions)

    print("\nEvaluation:")
    print(f"TN: {tn}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")
    print(f"TP: {tp}")
    print(f"Accuracy:    {accuracy:.4f}")
    print(f"Precision:   {precision:.4f}")
    print(f"Recall:      {recall:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"F1 Score:    {f1:.4f}")
