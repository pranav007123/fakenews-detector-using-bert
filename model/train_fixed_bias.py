import pandas as pd
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from transformers import (
    BertTokenizer, 
    BertForSequenceClassification, 
    Trainer, 
    TrainingArguments
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import os
import pickle
from datetime import datetime

class NewsDataset(Dataset):
    """Custom dataset for news classification with proper error handling"""
    def __init__(self, texts, labels, tokenizer, max_length=256):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = int(self.labels[idx])
        
        # Tokenize with proper error handling
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def compute_metrics(eval_pred):
    """Compute metrics for evaluation"""
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='binary')
    accuracy = accuracy_score(labels, predictions)
    
    return {
        'accuracy': accuracy,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def prepare_balanced_data():
    """Prepare balanced training and validation data"""
    print("=== Preparing Balanced Data ===")
    
    # Load data
    df = pd.read_csv('data/train.csv')
    print(f"Original data shape: {df.shape}")
    print(f"Original label distribution: {df['label'].value_counts().to_dict()}")
    
    # Create balanced dataset
    min_samples = min(df['label'].value_counts())
    print(f"Minimum samples per class: {min_samples}")
    
    # Sample equal number from each class
    fake_samples = df[df['label'] == 'fake'].sample(n=min_samples, random_state=42)
    real_samples = df[df['label'] == 'real'].sample(n=min_samples, random_state=42)
    
    balanced_df = pd.concat([fake_samples, real_samples]).sample(frac=1, random_state=42)
    print(f"Balanced data shape: {balanced_df.shape}")
    print(f"Balanced label distribution: {balanced_df['label'].value_counts().to_dict()}")
    
    # Create label mapping
    label_map = {'fake': 0, 'real': 1}
    balanced_df['label_id'] = balanced_df['label'].map(label_map)
    
    # Split into train and validation
    train_df, val_df = train_test_split(
        balanced_df, 
        test_size=0.2, 
        random_state=42, 
        stratify=balanced_df['label']
    )
    
    print(f"Train set: {train_df.shape}, Validation set: {val_df.shape}")
    print(f"Train label distribution: {train_df['label'].value_counts().to_dict()}")
    print(f"Val label distribution: {val_df['label'].value_counts().to_dict()}")
    
    return train_df, val_df, label_map

def train_model():
    """Train the model with proper bias prevention"""
    print("=== Starting Fixed Training ===")
    
    # Prepare data
    train_df, val_df, label_map = prepare_balanced_data()
    
    # Initialize tokenizer and model
    model_name = 'bert-base-uncased'
    tokenizer = BertTokenizer.from_pretrained(model_name)
    model = BertForSequenceClassification.from_pretrained(
        model_name, 
        num_labels=2,
        problem_type="single_label_classification"
    )
    
    # Create datasets
    train_dataset = NewsDataset(
        train_df['text'].tolist(), 
        train_df['label_id'].tolist(), 
        tokenizer
    )
    val_dataset = NewsDataset(
        val_df['text'].tolist(), 
        val_df['label_id'].tolist(), 
        tokenizer
    )
    
    # Training arguments with bias prevention
    training_args = TrainingArguments(
        output_dir='./results_fixed_bias',
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        warmup_steps=100,
        weight_decay=0.01,
        learning_rate=2e-5,
        logging_dir='./logs_fixed_bias',
        logging_steps=50,
        eval_steps=100,
        save_steps=200,
        save_total_limit=2,
        eval_strategy="steps",  # Changed from evaluation_strategy
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        seed=42,  # For reproducibility
        dataloader_num_workers=0,  # Avoid multiprocessing issues
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics
    )
    
    # Train the model
    print("\n=== Training Model ===")
    trainer.train()
    
    # Evaluate on validation set
    print("\n=== Evaluating on Validation Set ===")
    eval_results = trainer.evaluate()
    print(f"Validation Results: {eval_results}")
    
    # Test on a few samples to check for bias
    print("\n=== Testing for Bias ===")
    test_samples = [
        "This is a normal news article about technology and science.",
        "BREAKING: Scientists discover miracle cure that cures everything!",
        "According to a study published in Nature, researchers found new evidence.",
        "ALERT: Government hiding secret alien technology from public!"
    ]
    
    model.eval()
    with torch.no_grad():
        for i, text in enumerate(test_samples):
            inputs = tokenizer(
                text,
                truncation=True,
                padding=True,
                max_length=256,
                return_tensors="pt"
            )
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
    
    # Save the model
    print("=== Saving Model ===")
    save_dir = './saved_bert_model_fixed_bias'
    os.makedirs(save_dir, exist_ok=True)
    
    trainer.save_model(save_dir)
    tokenizer.save_pretrained(save_dir)
    
    # Save label mapping
    with open(os.path.join(save_dir, 'label_encoder.pkl'), 'wb') as f:
        pickle.dump(label_map, f)
    
    print(f"Model saved to {save_dir}")
    
    return model, tokenizer, label_map

if __name__ == "__main__":
    model, tokenizer, label_map = train_model()
