import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import BertTokenizerFast, BertForSequenceClassification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import numpy as np
import os
import pickle

# Corrected imports for older transformers versions
from transformers.trainer import Trainer
from transformers.training_args import TrainingArguments

# --- Configuration ---
MODEL_NAME = 'bert-base-uncased'
OUTPUT_DIR = './saved_bert_model_final'
LOGGING_DIR = './logs_final'
TRAIN_FILE = './data/train.csv'
TEST_FILE = './data/test.csv'

# --- 1. Data Preparation ---
def prepare_data():
    """Loads, samples, and balances the dataset."""
    print("--- Preparing Data ---")
    train_df = pd.read_csv(TRAIN_FILE)
    test_df = pd.read_csv(TEST_FILE)

    # Balance the training data by taking N samples from each class
    n_samples_per_class = 5000  # Increased sample size
    real_df = train_df[train_df['label'] == 'real'].sample(n=n_samples_per_class, random_state=42)
    fake_df = train_df[train_df['label'] == 'fake'].sample(n=n_samples_per_class, random_state=42)
    
    balanced_train_df = pd.concat([real_df, fake_df]).sample(frac=1, random_state=42).reset_index(drop=True)

    # Use a smaller, balanced test set for quicker evaluation
    test_real_df = test_df[test_df['label'] == 'real'].sample(n=1000, random_state=42)
    test_fake_df = test_df[test_df['label'] == 'fake'].sample(n=1000, random_state=42)
    balanced_test_df = pd.concat([test_real_df, test_fake_df]).sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"Using {len(balanced_train_df)} balanced training samples.")
    print(f"Using {len(balanced_test_df)} balanced test samples.")
    
    return balanced_train_df, balanced_test_df

class NewsDataset(torch.utils.data.Dataset):
    """Custom PyTorch Dataset for news text."""
    def __init__(self, texts, labels, tokenizer, max_len=256):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            return_token_type_ids=False,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

# --- 2. Training ---
def compute_metrics(pred):
    """Computes accuracy, precision, recall, and F1-score."""
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    
    # Calculate metrics using imported functions
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average='binary', pos_label=1)
    precision = precision_score(labels, preds, average='binary', pos_label=1)
    recall = recall_score(labels, preds, average='binary', pos_label=1)
    
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def main():
    train_df, test_df = prepare_data()
    
    # Map labels to integers
    labels_map = {'fake': 0, 'real': 1}
    train_df['label_id'] = train_df['label'].map(labels_map)
    test_df['label_id'] = test_df['label'].map(labels_map)

    # Initialize tokenizer and model
    tokenizer = BertTokenizerFast.from_pretrained('bert-base-uncased')
    model = BertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    
    # Create datasets
    train_dataset = NewsDataset(train_df['text'].tolist(), train_df['label_id'].tolist(), tokenizer)
    test_dataset = NewsDataset(test_df['text'].tolist(), test_df['label_id'].tolist(), tokenizer)
    
    # --- Simplified Training Arguments for Compatibility ---
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=2,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        warmup_steps=100,
        weight_decay=0.01,
        learning_rate=2e-5,
        logging_dir=LOGGING_DIR,
        logging_steps=100,
        save_steps=500,
        save_total_limit=2,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics
        # EarlyStoppingCallback removed for compatibility
    )

    # --- Start Training ---
    print("\n--- Starting Final Training ---")
    trainer.train()
    
    # --- Save the final model, tokenizer, and label mapping ---
    print("\n--- Saving Final Model ---")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    
    # Save the label mapping
    with open(os.path.join(OUTPUT_DIR, 'label_encoder.pkl'), 'wb') as f:
        pickle.dump(labels_map, f)

    # --- Evaluate and print confusion matrix ---
    from sklearn.metrics import confusion_matrix, classification_report
    print("\n--- Evaluating on Test Set ---")
    test_texts = test_df['text'].tolist()
    test_labels = test_df['label_id'].tolist()
    preds = []
    model.eval()
    with torch.no_grad():
        for text in test_texts:
            inputs = tokenizer(
                text,
                truncation=True,
                padding=True,
                max_length=256,
                return_tensors="pt"
            )
            outputs = model(**inputs)
            pred = torch.argmax(outputs.logits, dim=1).item()
            preds.append(pred)
    print("Confusion Matrix:")
    print(confusion_matrix(test_labels, preds))
    print("\nClassification Report:")
    print(classification_report(test_labels, preds, target_names=['fake', 'real']))
        
    print(f"\nTraining complete. Final model saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    main() 