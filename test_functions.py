import functions as fn

# Test load_data
df = fn.load_data()  # make sure 'wdbc-labels.csv' is in the same folder
print("Data loaded successfully!")
print(df.head())

# Test basic_stats
stats = fn.basic_stats(df.iloc[:, :-1])  # exclude label column
print("Basic stats calculated:")
for k, v in stats.items():
    if isinstance(v, dict):
        print(f"{k}: {list(v.items())[:3]} ...")  # preview first 3 items
    else:
        print(f"{k}: {v}")

# Test save_stats
fn.save_stats(stats, filename='test_stats.csv')
print("Stats saved to test_stats.csv")
