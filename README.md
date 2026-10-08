# Banknote Authentication Classification Training

This model is trained against UC Irvine's genuine/forged dataset to indicate if a banknote is genuine or forged based on 4 features:

1. variance
2. skewness
3. curtosis
4. entropy

The dataset is labeled as 1 (forged) and 0 (genuine).

I used a Logistic Regression model because the dataset has just 2 classes.

You can find the full report at `report.md`.

## How to run

First, [create](https://www.w3schools.com/python/python_virtualenv.asp) and activate a Python virtual environment according to your OS and install dependencies (for linux):

These commands were tested with Python 3.14. Run them from the extracted project directory using Bash on Linux.

```bash
python -m venv .venv
source ./.venv/bin/activate
```

```bash
pip install -r requirements.txt
```

Then, download the training data from UCI by running

```bash
python download.py
```

This will save the data to `data/banknote_authentication.csv` if it's not already there (it must be in this path for the training to correctly work)

Then, train the model by running:

```bash
python train.py
```

Then, you can use the provided script to predict results using the trained and saved model:

```bash
python predict.py data/sample_input.csv
```

This will output the predictions to `predictions.csv`

This will output a lot of the model evaluation statistics too.

You will find the model output and confusion matrix image in the `output` directory after you run `train.py`

## Expected data input to predict

The python script that loads the trained model `predict.py` expects a csv file with columns:

1. variance
2. skewness
3. curtosis
4. entropy
5. class (optional - if you want to test accuracy results)

## Citations

1. [Dataset](https://archive.ics.uci.edu/dataset/267/banknote%2Bauthentication)
2. [Logistic Regression Blog](https://www.datacamp.com/tutorial/understanding-logistic-regression-python)
3. [scikit-learn LogisticRegression Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
4. [GFG Tutorial](https://www.geeksforgeeks.org/machine-learning/ml-logistic-regression-using-python/)
5. [Choosing the Right Model](https://www.mathworks.com/campaigns/offers/next/choosing-the-best-machine-learning-classification-model-and-avoiding-overfitting.html)
