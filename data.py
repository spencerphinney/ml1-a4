#!.venv/bin/python

import pandas as pd
from sklearn.datasets import load_breast_cancer
import functions as fn

print("WDBC Data Analysis\n")

# Load data
df = fn.load_data()
print("Data loaded successfully.")

# create basic statistics for the whole data set
stats = fn.basic_stats(df)
fn.save_stats(stats, 'data_stats.csv')
print("Basic statistics saved to data_stats.csv.")

# visualize the whole data set
######## UNCOMMENT THIS NEXT LINE WHEN READY ############
#fn.visualize_data(df, 'data_stats')
print("Visualizations generated and saved as PNG files.")

# split data for training and testing
train_set, test_set = fn.shuffle_and_split_data(df, 0.15)

# save train and test set
######## UNCOMMENT THESE LINES WHEN READY ############
#train_set.to_csv('train_set.csv', index=False)
#test_set.to_csv('test_set.csv', index=False)
print("Train and test sets saved as train_set.csv and test_set.csv.\n")

# generate and save stats for train and test
train_stats = fn.basic_stats(train_set)
fn.save_stats(train_stats, 'train_stats.csv')
test_stats = fn.basic_stats(test_set)
fn.save_stats(test_stats, 'test_stats.csv')
print("Train and test set statistics saved as train_stats.csv and test_stats.csv.\n")

# visualize train and test set
######## UNCOMMENT THESE LINES WHEN READY ############
#fn.visualize_data(train_set, 'train_stats')
#fn.visualize_data(test_set, 'test_stats')
