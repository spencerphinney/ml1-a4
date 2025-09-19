# ################################################
# Name: David Phinney
# Assignment: Simple Data Modeling and Evaluation
# Purpose: To recreate what we learned in the last
#          assignment and then add modeling and 
#          evaluation.
# ###############################################

#!.venv/bin/python

import pandas as pd
from sklearn.datasets import load_breast_cancer
import functions as fn

print("WDBC Data Analysis\n")

# Load data
df = fn.load_data()
print("Data loaded successfully.")

# Convert labels to numeric for modeling (B -> 0, M -> 1)
df['label'] = df['label'].map({'B': 0, 'M': 1})

# create basic statistics for the whole data set
# Note: Passing df.iloc[:, :-1] to basic_stats to exclude the label column.
# This keeps consistency with the previous assignment’s approach
# instead of refactoring basic_stats to handle labels internally.
# Original: stats = fn.basic_stats(df)  # left here for easy reversion
stats = fn.basic_stats(df.iloc[:, :-1])  # exclude label column for numeric stats
fn.save_stats(stats, 'data_stats.csv')
print("Basic statistics saved to data_stats.csv.")


# visualize the whole data set
fn.visualize_data(df, 'data_stats')
print("Visualizations generated and saved as PNG files.")

# split data for training and testing
train_set, test_set = fn.shuffle_and_split_data(df, 0.15)


# save train and test set
train_set.to_csv('train_set.csv', index=False)
test_set.to_csv('test_set.csv', index=False)
print("Train and test sets saved as train_set.csv and test_set.csv.\n")

# generate and save stats for train and test
# Consistency choice: exclude label column manually instead of changing basic_stats.
# Original: train_stats = fn.basic_stats(train_set)  # left here for easy reversion
train_stats = fn.basic_stats(train_set.iloc[:, :-1])
fn.save_stats(train_stats, 'train_stats.csv')
# Consistency choice: exclude label column manually instead of changing basic_stats.
# Original: test_stats = fn.basic_stats(test_set)  # left here for easy reversion
test_stats = fn.basic_stats(test_set.iloc[:, :-1])
fn.save_stats(test_stats, 'test_stats.csv')
print("Train and test set statistics saved as train_stats.csv and test_stats.csv.\n")


# visualize train and test set
fn.visualize_data(train_set, 'train_stats')
fn.visualize_data(test_set, 'test_stats')
