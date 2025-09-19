# ################################################
# Name: David Phinney
# Assignment: Simple Data Modeling and Evaluation
# Purpose: To recreate what we learned in the last
#          assignment and then add modeling and 
#          evaluation.
# #################################################

#!.venv/bin/python

import pandas as pd
from sklearn.datasets import load_breast_cancer
import functions as fn

def main():
    print("WDBC Modeling\n")

    # Load data from train_set.csv
    train = pd.read_csv('train_set.csv')
    test = pd.read_csv('test_set.csv')

    # Train a model
    model = fn.train_model(train)
    print("Model trained successfully.")
    # Evaluate the model
    metrics = fn.evaluate_model(model, test)
    fn.save_metrics(metrics, 'model_metrics.csv')
    print("Model evaluation metrics saved to model_metrics.csv.\n")
    print(metrics)

if __name__ == "__main__":
    main()
