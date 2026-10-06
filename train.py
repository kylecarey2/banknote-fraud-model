from time import perf_counter

from sklearn import metrics
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from ucimlrepo import fetch_ucirepo
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pickle
import pandas as pd

os.makedirs("output", exist_ok=True)

try:
    data = pd.read_csv("data/banknote_authentication.csv")
except:
    print("ERROR: missing training data. run download.py to download training data")
    exit(1)

X = data.drop(columns=["class"])
y = data["class"]

# split train and testing data, keeping same ratios
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=2, stratify=y
)

# create LogisticRegression and fit the model to training data
train_start = perf_counter()
logreg = LogisticRegression()
logreg.fit(X_train, y_train)
train_end = perf_counter()

train_time = train_end - train_start
print(f"Training time: {train_time:.6f}")

# save model weights
with open("output/model.pkl", "wb") as file:
    pickle.dump(logreg, file)

# predict using trained model
y_pred = logreg.predict(X_test)

# calculate metrics and report them
cnf_matrix = metrics.confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cnf_matrix.ravel()

accuracy = metrics.accuracy_score(y_test, y_pred)
precision = metrics.precision_score(y_test, y_pred)
recall = metrics.recall_score(y_test, y_pred)
f1 = metrics.f1_score(y_test, y_pred)
specificity = tn / (tn + fp)

print(f"TN: {tn}")
print(f"FP: {fp}")
print(f"FN: {fn}")
print(f"TP: {tp}")

print(f"Accuracy:    {accuracy:.4f}")
print(f"Precision:   {precision:.4f}")
print(f"Recall:      {recall:.4f}")
print(f"Specificity: {specificity:.4f}")
print(f"F1 Score:    {f1:.4f}")

# labels containing both confusion matrix category and count
labels = np.array([[f"TN\n{tn}", f"FP\n{fp}"], [f"FN\n{fn}", f"TP\n{tp}"]])

fig, ax = plt.subplots()

sns.heatmap(
    cnf_matrix,
    annot=labels,
    fmt="",
    cmap="YlGnBu",
    xticklabels=["Genuine (0)", "Forged (1)"],
    yticklabels=["Genuine (0)", "Forged (1)"],
    ax=ax,
)

ax.set_title("Confusion Matrix")
ax.set_xlabel("Predicted Label")
ax.set_ylabel("Actual Label")

plt.tight_layout()

plt.savefig("output/confusion_matrix.png", dpi=300, bbox_inches="tight")

# find incorrect predictions
probabilities = logreg.predict_proba(X_test)[:, 1]

incorrect = X_test.copy()
incorrect["actual"] = y_test
incorrect["predicted"] = y_pred
incorrect["prob_class1"] = probabilities

incorrect = incorrect[incorrect["actual"] != incorrect["predicted"]]

print("\nMisclassified examples:")
print(incorrect)

print(f"Intercept: {logreg.intercept_[0]:.4f}")

# compare to baseline of most frequent evaluation
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)

y_base = baseline.predict(X_test)
baseline_accuracy = metrics.accuracy_score(y_test, y_base)

print(f"Baseline accuracy: {baseline_accuracy:.4f}")
print(f"LogReg   accuracy: {accuracy:.4f}")

# write some sample (test) data to a csv
# create a small labeled sample file to test predict.py
test_data = X_test.copy()
test_data["class"] = y_test

sample_0 = test_data[test_data["class"] == 0].head(5)
sample_1 = test_data[test_data["class"] == 1].head(5)

sample = pd.concat([sample_0, sample_1])

# shuffle them so classes aren't grouped together
sample = sample.sample(frac=1, random_state=2)

os.makedirs("data", exist_ok=True)
sample.to_csv("data/sample_input.csv", index=False)
