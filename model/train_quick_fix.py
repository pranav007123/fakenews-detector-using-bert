import pandas as pd
import torch
import numpy as np
from torch.utils.data import Dataset
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import os
import pickle

class NewsDataset(Dataset):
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

def main():
    print("=== Quick Model Training for Bias Fix ===")
    
    # Load and prepare data - use smaller sample for faster training
    df = pd.read_csv('data/train.csv')
    print(f"Original data shape: {df.shape}")
    
    # Create smaller balanced dataset for quick training
    sample_size = 2000  # Much smaller for quick training
    fake_samples = df[df['label'] == 'fake'].sample(n=sample_size, random_state=42)
    real_samples = df[df['label'] == 'real'].sample(n=sample_size, random_state=42)
    
    balanced_df = pd.concat([fake_samples, real_samples]).sample(frac=1, random_state=42)
    print(f"Balanced sample shape: {balanced_df.shape}")
    print(f"Label distribution: {balanced_df['label'].value_counts().to_dict()}")
    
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
    
    print(f"Train: {train_df.shape}, Val: {val_df.shape}")
    
    # Initialize model and tokenizer
    model_name = 'bert-base-uncased'
    tokenizer = BertTokenizer.from_pretrained(model_name)
    model = BertForSequenceClassification.from_pretrained(
        model_name, 
        num_labels=2,
        problem_type="single_label_classification"
    )
    
    # Create datasets
    train_dataset = NewsDataset(train_df['text'].tolist(), train_df['label_id'].tolist(), tokenizer)
    val_dataset = NewsDataset(val_df['text'].tolist(), val_df['label_id'].tolist(), tokenizer)
    
    # Quick training arguments
    training_args = TrainingArguments(
        output_dir='./results_quick_fix',
        num_train_epochs=2,  # Reduced epochs
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        warmup_steps=50,
        weight_decay=0.01,
        learning_rate=2e-5,
        logging_dir='./logs_quick_fix',
        logging_steps=20,
        eval_steps=50,
        save_steps=100,
        save_total_limit=1,
        eval_strategy="steps",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        seed=42,
        dataloader_num_workers=0,
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics
    )
    
    # Train
    print("\n=== Training Model ===")
    trainer.train()
    
    # Evaluate
    print("\n=== Evaluating ===")
    eval_results = trainer.evaluate()
    print(f"Validation Results: {eval_results}")
    
    # Test for bias
    print("\n=== Testing for Bias ===")
    test_samples = [
        "This is a normal news article about technology and science.",
        "BREAKING: Scientists discover miracle cure that cures everything!",
        "According to a study published in Nature, researchers found new evidence.",
        "ALERT: Government hiding secret alien technology from public!",
        "The weather today is sunny and warm.",
        "Officials say the new policy will help improve public health."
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
    
    # Save model
    print("=== Saving Model ===")
    save_dir = './saved_bert_model_quick_fix'
    os.makedirs(save_dir, exist_ok=True)
    
    trainer.save_model(save_dir)
    tokenizer.save_pretrained(save_dir)
    
    with open(os.path.join(save_dir, 'label_encoder.pkl'), 'wb') as f:
        pickle.dump(label_map, f)
    
    print(f"Model saved to {save_dir}")
    
    return model, tokenizer, label_map

if __name__ == "__main__":
    model, tokenizer, label_map = main()
