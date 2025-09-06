
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression

def load_data():
    pass # erase these lines and create this function
         # similar to what you did in the previous homework

def basic_stats(df):
    pass # erase these lines and create this function
         # similar to what you did in the previous homework


def save_stats(stats, filename='stats.csv'):
    pass # erase these lines and create this function
         # similar to what you did in the previous homework

def visualize_data(df, filename):
    # This function is completed for you
    # study it and then replace this comment
    # with a proper function comment header

    # Histogram of a feature
    plt.figure(figsize=(10, 6))
    sns.histplot(df['mean radius'], bins=30, kde=True)
    plt.title('Histogram of Mean Radius')
    plt.xlabel('Mean Radius')
    plt.ylabel('Frequency')
    plt.savefig(filename + 'histogram_mean_radius.png')
    plt.close()

    # Boxplot of a feature by label
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='label', y='mean texture', data=df)
    plt.title('Boxplot of Mean Texture by Label')
    plt.xlabel('Label (0 = Benign, 1 = Malignant)')
    plt.ylabel('Mean Texture')
    plt.savefig(filename + 'boxplot_mean_texture.png')
    plt.close()

    # Pairplot of selected features
    selected_features = ['mean radius', 'mean texture', 'mean perimeter', 'mean area', 'label']
    sns.pairplot(df[selected_features], hue='label', diag_kind='kde')
    plt.savefig(filename + 'pairplot_selected_features.png')
    plt.close()

def shuffle_and_split_data(data, test_ratio):
    return None, None # erase these lines and create this function
                      # the code for this is in your textbook
                      # in the section "Create A Test Set"

def train_model(train):
    # linear regression model
    model = LogisticRegression(max_iter=10000)
    X_train = train.drop(columns=['label'])
    y_train = train['label']
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, test):
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

    X_test = test.drop(columns=['label'])
    y_test = test['label']
    y_pred = model.predict(X_test)

    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred)
    }
    return metrics

def save_metrics(metrics, filename):
    pass # erase these line and create this function
         # similar to what you did in the save_stats function
