#!/usr/bin/env python3
"""
Final training script to fix the model bias issue
"""

import pandas as pd
import torch
import numpy as np
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import os
import pickle
import sys

def main():
    print("=" * 50)
    print("FAKE NEWS DETECTOR - MODEL TRAINING")
    print("=" * 50)
    
    try:
        # Load data
        print("\n1. Loading data...")
        df = pd.read_csv('data/train.csv')
        print(f"   ✓ Data loaded: {df.shape}")
        print(f"   ✓ Label distribution: {df['label'].value_counts().to_dict()}")
        
        # Create balanced dataset
        print("\n2. Creating balanced dataset...")
        sample_size = 1000  # Smaller for faster training
        fake_samples = df[df['label'] == 'fake'].sample(n=sample_size, random_state=42)
        real_samples = df[df['label'] == 'real'].sample(n=sample_size, random_state=42)
        balanced_df = pd.concat([fake_samples, real_samples]).sample(frac=1, random_state=42)
        
        print(f"   ✓ Balanced sample: {balanced_df.shape}")
        print(f"   ✓ Sample distribution: {balanced_df['label'].value_counts().to_dict()}")
        
        # Create label mapping
        label_map = {'fake': 0, 'real': 1}
        balanced_df['label_id'] = balanced_df['label'].map(label_map)
        
        # Split data
        print("\n3. Splitting data...")
        train_df, val_df = train_test_split(
            balanced_df, 
            test_size=0.2, 
            random_state=42, 
            stratify=balanced_df['label']
        )
        print(f"   ✓ Train: {train_df.shape}, Val: {val_df.shape}")
        
        # Initialize model
        print("\n4. Initializing model...")
        model_name = 'bert-base-uncased'
        tokenizer = BertTokenizer.from_pretrained(model_name)
        model = BertForSequenceClassification.from_pretrained(model_name, num_labels=2)
        print("   ✓ Model and tokenizer loaded")
        
        # Test untrained model
        print("\n5. Testing untrained model...")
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
                print(f"   Sample {i+1}: {text[:40]}...")
                print(f"     Predicted: {predicted_label} (confidence: {confidence:.4f})")
                print(f"     Probabilities: fake={probabilities[0][0]:.4f}, real={probabilities[0][1]:.4f}")
        
        # Create datasets
        print("\n6. Creating datasets...")
        
        class NewsDataset(torch.utils.data.Dataset):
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
        
        train_dataset = NewsDataset(train_df['text'].tolist(), train_df['label_id'].tolist(), tokenizer)
        val_dataset = NewsDataset(val_df['text'].tolist(), val_df['label_id'].tolist(), tokenizer)
        print("   ✓ Datasets created")
        
        # Training arguments
        print("\n7. Setting up training...")
        training_args = TrainingArguments(
            output_dir='./results_final_fix',
            num_train_epochs=1,  # Just 1 epoch for quick training
            per_device_train_batch_size=8,
            per_device_eval_batch_size=8,
            warmup_steps=50,
            weight_decay=0.01,
            learning_rate=2e-5,
            logging_dir='./logs_final_fix',
            logging_steps=10,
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
        
        def compute_metrics(eval_pred):
            predictions, labels = eval_pred
            predictions = np.argmax(predictions, axis=1)
            precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='binary')
            accuracy = accuracy_score(labels, predictions)
            return {'accuracy': accuracy, 'f1': f1, 'precision': precision, 'recall': recall}
        
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            compute_metrics=compute_metrics
        )
        print("   ✓ Trainer configured")
        
        # Train
        print("\n8. Training model...")
        trainer.train()
        print("   ✓ Training completed")
        
        # Evaluate
        print("\n9. Evaluating model...")
        eval_results = trainer.evaluate()
        print(f"   ✓ Validation Results: {eval_results}")
        
        # Test trained model
        print("\n10. Testing trained model...")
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
                print(f"   Sample {i+1}: {text[:40]}...")
                print(f"     Predicted: {predicted_label} (confidence: {confidence:.4f})")
                print(f"     Probabilities: fake={probabilities[0][0]:.4f}, real={probabilities[0][1]:.4f}")
        
        # Save model
        print("\n11. Saving model...")
        save_dir = './saved_bert_model_final_fix'
        os.makedirs(save_dir, exist_ok=True)
        
        trainer.save_model(save_dir)
        tokenizer.save_pretrained(save_dir)
        
        with open(os.path.join(save_dir, 'label_encoder.pkl'), 'wb') as f:
            pickle.dump(label_map, f)
        
        print(f"   ✓ Model saved to {save_dir}")
        
        print("\n" + "=" * 50)
        print("TRAINING COMPLETED SUCCESSFULLY!")
        print("=" * 50)
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error during training: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
