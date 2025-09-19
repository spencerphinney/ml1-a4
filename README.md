# Assignment 4: Simple Data Modeling and Evaluation - WDBC Breast Cancer Dataset

## Author
David Phinney

## Project Purpose
The purpose of this project is to learn how to perform data analysis, modeling, and evaluation using the Wisconsin Diagnostic Breast Cancer (WDBC) dataset. This project extends the previous assignment by adding model training and evaluation to the workflow. The project demonstrates the use of Python’s data processing, visualization, and machine learning tools including Pandas, scikit-learn, NumPy, Matplotlib, and Seaborn.

Key steps in the project:

- Load numeric feature data from scikit-learn and corresponding labels from `wdbc-labels.csv`.  
- Combine features and labels into a single Pandas DataFrame.  
- Compute basic statistics for the dataset and save to CSV files.  
- Generate visualizations for exploratory data analysis.  
- Shuffle and split the dataset into training and test sets.  
- Train a Logistic Regression model on the training set.  
- Evaluate the model on the test set using accuracy, precision, recall, and F1-score.  
- Save model evaluation metrics to CSV for further review.  

## Files
- **data.py**  
  Loads and prepares the WDBC dataset, computes statistics, generates visualizations, and splits data into training and test sets.  

- **functions.py**  
  Contains reusable functions for:
  - `load_data()` — loads WDBC features and labels into a DataFrame.  
  - `basic_stats()` — computes statistics for numeric columns.  
  - `save_stats()` — saves statistics to CSV.  
  - `visualize_data()` — creates histograms, boxplots, and pairplots.  
  - `shuffle_and_split_data()` — shuffles and splits the dataset.  
  - `train_model()` — trains a logistic regression model.  
  - `evaluate_model()` — computes model performance metrics.  
  - `save_metrics()` — saves model metrics to CSV.  

- **model.py**  
  Main driver for training and evaluating the model using pre-saved `train_set.csv` and `test_set.csv`.  

- **wdbc-labels.csv**  
  Contains labels (B = benign, M = malignant) corresponding to each row of the dataset.  

- **train_set.csv / test_set.csv**  
  Generated splits of the WDBC dataset.  

- **data_stats.csv / train_stats.csv / test_stats.csv**  
  Basic statistics for the full dataset, training set, and test set, respectively.  

- **model_metrics.csv**  
  Saved evaluation metrics of the trained model.  

- **README.md**  
  This documentation.  

- **.gitignore**  
  Configured to ignore CSVs generated during analysis, except `wdbc-labels.csv` and source code files.  

## Requirements
- Python 3.x  
- Pandas  
- NumPy  
- scikit-learn  
- Matplotlib  
- Seaborn  

## Build & Run Instructions

Follow these steps to set up and run the project locally.

### 1. Prerequisites
*   **Python 3.x** must be installed. Download it from [python.org](https://www.python.org/downloads/).  
*   **Git** must be installed to clone the repository. Download from [git-scm.com](https://git-scm.com/).  

### 2. Clone the Repository

```bash
git clone git@github.com:ACC-Computer-Science-Fall-2025/wdbc-analysis-davidACCdev.git
cd <your-repo-name>
```

### 3. Set Up a Virtual Environment
#### On macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```
#### On Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 4. Install Dependencies

Install all required Python packages using pip.

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### 5. Run the Application

With your virtual environment activated, run the main script to execute the program:

```bash
python data.py
```
This will:

1. Load the WDBC feature dataset and wdbc-labels.csv.

2. Combine features and labels into a single DataFrame.

3. Compute basic statistics for the dataset and save to data_stats.csv.

4. Generate visualizations (histograms, boxplots, pairplots).

5. Shuffle and split the dataset into train_set.csv and test_set.csv.

6. Compute and save statistics for the training and test sets.

### 6. Train and Evaluate Model

```bash
python model.py
```
This will:

1. Load train_set.csv and test_set.csv.

2. Train a Logistic Regression model on the training set.

3. Evaluate the model on the test set using accuracy, precision, recall, and F1-score.

4. Save evaluation metrics to model_metrics.csv.

5. Print metrics to the console.

#### Notes

- Label conversion (B → 0, M → 1) is done in data.py to prepare for modeling.

- Visualizations are saved as PNG files in the working directory.

- Statistics are calculated excluding the label column to match numeric analysis requirements.

- Only generated CSVs and PNGs are ignored in Git; wdbc-labels.csv and source files are tracked.

- This workflow demonstrates reproducible data preparation, exploration, modeling, and evaluation using Python.
