import os
import pandas as pd

# Test the exact path that the training script is trying to use
data_dir = '../data'
train_path = os.path.join(data_dir, 'train.csv')

print(f"Current working directory: {os.getcwd()}")
print(f"Looking for file at: {os.path.abspath(train_path)}")
print(f"File exists: {os.path.exists(train_path)}")

# Try reading the file
try:
    df = pd.read_csv(train_path)
    print(f"Successfully read file with {len(df)} rows")
    print(f"Columns: {list(df.columns)}")
    print(f"First few rows:")
    print(df.head())
except Exception as e:
    print(f"Error reading file: {e}")

# Also try the absolute path
absolute_path = os.path.abspath('data/train.csv')
print(f"\nTrying absolute path: {absolute_path}")
print(f"File exists: {os.path.exists(absolute_path)}") 