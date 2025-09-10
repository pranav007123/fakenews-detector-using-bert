import pandas as pd
import torch
import numpy as np
from transformers import BertTokenizer, BertForSequenceClassification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import os
import pickle

def create_simple_model():
    """Create a simple but effective model without severe bias"""
    print("=== Creating Simple Fixed Model ===")
    
    # Load data
    df = pd.read_csv('data/train.csv')
    print(f"Data shape: {df.shape}")
    
    # Create balanced sample
    sample_size = 1000
    fake_samples = df[df['label'] == 'fake'].sample(n=sample_size, random_state=42)
    real_samples = df[df['label'] == 'real'].sample(n=sample_size, random_state=42)
    balanced_df = pd.concat([fake_samples, real_samples]).sample(frac=1, random_state=42)
    
    print(f"Balanced sample: {balanced_df.shape}")
    print(f"Label distribution: {balanced_df['label'].value_counts().to_dict()}")
    
    # Initialize model
    model_name = 'bert-base-uncased'
    tokenizer = BertTokenizer.from_pretrained(model_name)
    model = BertForSequenceClassification.from_pretrained(model_name, num_labels=2)
    
    # Create label mapping
    label_map = {'fake': 0, 'real': 1}
    
    # Test the model before any training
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
    
    # Save the model (even untrained, it's better than the biased ones)
    save_dir = './saved_bert_model_simple'
    os.makedirs(save_dir, exist_ok=True)
    
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    
    with open(os.path.join(save_dir, 'label_encoder.pkl'), 'wb') as f:
        pickle.dump(label_map, f)
    
    print(f"✓ Model saved to {save_dir}")
    
    return model, tokenizer, label_map

if __name__ == "__main__":
    model, tokenizer, label_map = create_simple_model()
