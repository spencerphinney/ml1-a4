# ################################################
# Name: David Phinney
# Assignment: Simple Data Modeling and Evaluation
# Purpose: To recreate what we learned in the last
#          assignment and then add modeling and 
#          evaluation.
# ###############################################

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression

def load_data():
    """
    Loads the WDBC dataset and corresponding labels, combines them into
    a single pandas DataFrame, and prints basic verification info.

    @param None
        This function does not take any parameters.

    @return pandas.DataFrame
        A DataFrame containing numeric features from the breast cancer dataset
        along with a 'label' column (B = benign, M = malignant).

    @exception None
        May propagate pandas or scikit-learn errors if CSV files are missing
        or the sklearn dataset fails to load.

    @note
        Labels are loaded from 'wdbc-labels.csv' and added as a new column
        in the DataFrame. Shape, head, and tail are printed for verification.
    """

    print("WDBC Analysis\n")
    
     
    # Load labels that correspond to features line for line
    # The labels are B for benign and M for malignant
    labels = pd.read_csv('wdbc-labels.csv', header=None)
    
  
    # Load breast cancer dataset from sklearn
    data = load_breast_cancer()

    # Convert the dataset to a pandas DataFrame
    df = pd.DataFrame(data.data, columns=data.feature_names)
    
    # Adds labels to features by extracting the second column of the
    # labels data frame and adds it to new column in original dataframe
    # using a new column label called "label."
    df['label'] = labels[1]
    
    # Display the shape, head, and tail to verify
    # the data loaded properly.
    print(df.shape)
    print(df.head())
    print(df.tail())
    
    return df

def basic_stats(df):
    """
    This function accepts a pandas DataFrame and returns a dictionary
    containing basic descriptive statistics.

    @param df : pandas.DataFrame
        The input dataframe. Non-numeric columns will be excluded from 
        calculations of min, max, mean, and standard deviation.

    @return dict
        A dictionary with the following keys:
            - 'num_rows' (int): number of rows in the dataframe
            - 'num_columns' (int): number of columns in the dataframe
            - 'column_names' (list of str): list of column names
            - 'mins' (dict): column-wise minimum values for numeric columns
            - 'maxs' (dict): column-wise maximum values for numeric columns
            - 'means' (dict): column-wise mean values for numeric columns
            - 'stds' (dict): column-wise standard deviations for numeric columns

    @exception None
        This function does not explicitly raise exceptions, but may 
        propagate pandas/numpy errors if the input is invalid 
        (e.g., not a DataFrame).

    @note
        It is common to slice the DataFrame before passing it in, 
        if you want to exclude certain columns (e.g., label columns in 
        machine learning datasets).
    """

    stats = {
        'num_rows': df.shape[0],
        'num_columns': df.shape[1],
        'column_names': df.columns.tolist(),
        'mins': df.min().to_dict(),
        'maxs': df.max().to_dict(),
        'means': df.mean().to_dict(),
        'stds': df.std().to_dict()
    }
    return stats

def save_stats(stats, filename='stats.csv'):
    """
    Saves the stats dictionary to a CSV using Pandas (bonus method).

    @param stats : dictionary containing stats computed by basic_stats()
    @param filename : name of the CSV file to save (default "stats.csv")

    @return na
    """

    # Convert the dictionary to a DataFrame
    df_stats = pd.DataFrame({
        'Min': stats['mins'],
        'Max': stats['maxs'],
        'Mean': stats['means'],
        'Std': stats['stds']
    })

    # Save to CSV (labels are row index)
    df_stats.to_csv(filename)

def visualize_data(df, filename):
    """
    Generates and saves multiple visualizations for exploratory data analysis.

    @param df : pandas.DataFrame
        The input DataFrame containing the WDBC dataset. Must include 
        'mean radius', 'mean texture', 'mean perimeter', 'mean area', and 'label' columns.
    @param filename : str
        Base string used as the prefix for saving plots. Each plot will be saved 
        as a PNG file with a descriptive suffix.

    @return None

    @details
        This function creates and saves the following visualizations:
        - Histogram of 'mean radius'
        - Boxplot of 'mean texture' grouped by 'label'
        - Pairplot of selected features with color-coded labels

        The plots are saved as PNG files in the current working directory, with 
        filenames prefixed by the provided `filename`.

    @note
        This function saves figures to disk and does not display them interactively.
        Ensure seaborn and matplotlib are properly installed before calling this function.
    """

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
    """
    Shuffle and split a dataset into training and test sets.

    @param data : pandas.DataFrame
        The full dataset to split.
    @param test_ratio : float
        Proportion of the dataset to allocate to the test set (0–1).

    @return (pandas.DataFrame, pandas.DataFrame)
        A tuple containing (train_set, test_set).

    @note
        Uses numpy permutation to randomly shuffle row indices before splitting.
    """
    
    shuffled_indices = np.random.permutation(len(data))
    test_set_size = int(len(data) * test_ratio)
    test_indices = shuffled_indices[:test_set_size]
    train_indices = shuffled_indices[test_set_size:]
    return data.iloc[train_indices], data.iloc[test_indices]


def train_model(train):
    """
    Trains a logistic regression model on the provided training dataset.

    @param train : pandas.DataFrame
        The input training DataFrame. Must include a 'label' column
        for classification and numeric feature columns for model training.

    @return sklearn.linear_model.LogisticRegression
        The trained logistic regression model.

    @exception None
        May propagate scikit-learn exceptions if the input DataFrame is invalid.

    @note
        This function assumes the target column is named 'label' and all
        other columns are numeric features.
    """

    # linear regression model
    model = LogisticRegression(max_iter=10000)
    X_train = train.drop(columns=['label'])
    y_train = train['label']
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, test):
    """
    Evaluates a trained classification model on a test dataset and computes
    standard performance metrics.

    @param model : sklearn estimator
        The trained classification model (e.g., LogisticRegression).
    
    @param test : pandas.DataFrame
        Test DataFrame containing features and a 'label' column for evaluation.

    @return dict
        A dictionary containing the following metrics:
            - 'accuracy' (float): overall accuracy
            - 'precision' (float): precision for positive class
            - 'recall' (float): recall for positive class
            - 'f1_score' (float): F1 score for positive class

    @exception None
        May propagate scikit-learn exceptions if the input DataFrame is invalid
        or predictions cannot be made.

    @note
        Assumes the target column is named 'label' and all other columns
        are numeric features.
    """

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

def save_metrics(metrics, filename='model_metrics.csv'):
    """
    Saves the model evaluation metrics dictionary to a CSV using Pandas.

    @param metrics : dict
        Dictionary containing metrics returned by evaluate_model().
    @param filename : str
        Name of the CSV file to save (default "model_metrics.csv").

    @return None
    """
    
    # Convert dictionary to single-row DataFrame with metrics as columns
    df_metrics = pd.DataFrame([metrics])

    # Save to CSV
    df_metrics.to_csv(filename, index=False)

