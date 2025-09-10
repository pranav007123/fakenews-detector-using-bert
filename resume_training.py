import pandas as pd
import torch
import numpy as np
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import os
import pickle

print("=== RESUMING MODEL TRAINING ===")

# Check data
df = pd.read_csv('data/train.csv')
print(f"✓ Data loaded: {df.shape}")
print(f"✓ Label distribution: {df['label'].value_counts().to_dict()}")

# Create balanced dataset
sample_size = 2000  # Reasonable size for quick training
fake_samples = df[df['label'] == 'fake'].sample(n=sample_size, random_state=42)
real_samples = df[df['label'] == 'real'].sample(n=sample_size, random_state=42)
balanced_df = pd.concat([fake_samples, real_samples]).sample(frac=1, random_state=42)

print(f"✓ Balanced sample: {balanced_df.shape}")
print(f"✓ Sample distribution: {balanced_df['label'].value_counts().to_dict()}")

# Create label mapping
label_map = {'fake': 0, 'real': 1}
balanced_df['label_id'] = balanced_df['label'].map(label_map)

# Split data
train_df, val_df = train_test_split(
    balanced_df, 
    test_size=0.2, 
    random_state=42, 
    stratify=balanced_df['label']
)

print(f"✓ Train: {train_df.shape}, Val: {val_df.shape}")

# Initialize model
model_name = 'bert-base-uncased'
tokenizer = BertTokenizer.from_pretrained(model_name)
model = BertForSequenceClassification.from_pretrained(model_name, num_labels=2)

print("✓ Model initialized")

# Test untrained model first
print("\n=== Testing Untrained Model ===")
test_samples = [
    "This is a normal news article about technology.",
    "BREAKING: Scientists discover miracle cure that cures everything!",
    "According to a study published in Nature, researchers found new evidence.",
    "The weather today is sunny and warm."
]

model.eval()
with torch.no_grad():
    for i, text in enumerate(test_samples):
        inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=256)
        outputs = model(**inputs)
        logits = outputs.logits
        probabilities = torch.softmax(logits, dim=1)
        predicted_class = int(torch.argmax(probabilities, dim=1).item())
        confidence = probabilities[0][predicted_class].item()
        
        predicted_label = "fake" if predicted_class == 0 else "real"
        print(f"Sample {i+1}: {text[:50]}...")
        print(f"  Predicted: {predicted_label} (confidence: {confidence:.4f})")
        print(f"  Probabilities: fake={probabilities[0][0]:.4f}, real={probabilities[0][1]:.4f}")
        print()

print("=== Ready to proceed with training ===")
