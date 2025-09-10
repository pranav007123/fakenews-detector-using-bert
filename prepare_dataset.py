import os
import pandas as pd
from sklearn.model_selection import train_test_split

# Ensure data directory exists
os.makedirs('data', exist_ok=True)

# Read the datasets from the data folder
fake = pd.read_csv('data/Fake.csv')
true = pd.read_csv('data/True.csv')

# Add label columns
fake['label'] = 'fake'
true['label'] = 'real'

# Combine datasets
combined = pd.concat([fake, true], ignore_index=True)

# Shuffle the combined dataset
combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)

# Save the full combined dataset
combined.to_csv('data/dataset.csv', index=False)

# Split into train and test sets
train, test = train_test_split(combined, test_size=0.2, random_state=42, stratify=combined['label'])

# Save train and test sets
train.to_csv('data/train.csv', index=False)
test.to_csv('data/test.csv', index=False)

print('Dataset prepared! Files saved in data/: dataset.csv, train.csv, test.csv') 