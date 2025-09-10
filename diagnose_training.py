import pandas as pd
import torch
from transformers import BertTokenizer, BertForSequenceClassification
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

def diagnose_training_issue():
    """Diagnose what's causing the model bias issue"""
    
    print("=== DIAGNOSING TRAINING ISSUE ===\n")
    
    # 1. Check data
    print("1. Checking data...")
    df = pd.read_csv('data/train.csv')
    print(f"   Data shape: {df.shape}")
    print(f"   Label distribution: {df['label'].value_counts().to_dict()}")
    print(f"   Label balance: {df['label'].value_counts(normalize=True).to_dict()}")
    
    # 2. Check label encoding
    print("\n2. Checking label encoding...")
    label_encoder = LabelEncoder()
    label_encoder.fit(['fake', 'real'])
    print(f"   Classes: {label_encoder.classes_}")
    print(f"   Mapping: {dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))}")
    
    # 3. Test with a small sample
    print("\n3. Testing with small balanced sample...")
    sample_size = 1000
    
    # Get balanced sample
    fake_samples = df[df['label'] == 'fake'].sample(n=sample_size//2, random_state=42)
    real_samples = df[df['label'] == 'real'].sample(n=sample_size//2, random_state=42)
    balanced_df = pd.concat([fake_samples, real_samples]).sample(frac=1, random_state=42)
    
    print(f"   Balanced sample: {balanced_df['label'].value_counts().to_dict()}")
    
    # 4. Test label encoding
    print("\n4. Testing label encoding...")
    encoded_labels = label_encoder.transform(balanced_df['label'])
    print(f"   Encoded labels sample: {encoded_labels[:10]}")
    print(f"   Unique encoded labels: {np.unique(encoded_labels)}")
    print(f"   Label distribution: {np.bincount(encoded_labels)}")
    
    # 5. Test model initialization
    print("\n5. Testing model initialization...")
    model_name = 'bert-base-uncased'
    tokenizer = BertTokenizer.from_pretrained(model_name)
    model = BertForSequenceClassification.from_pretrained(model_name, num_labels=2)
    
    # Test with a few samples
    test_texts = balanced_df['text'].head(5).tolist()
    test_labels = encoded_labels[:5]
    
    print("   Testing predictions on sample texts:")
    model.eval()
    with torch.no_grad():
        for i, (text, true_label) in enumerate(zip(test_texts, test_labels)):
            inputs = tokenizer(
                text[:100],  # Truncate for display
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
            
            true_label_name = label_encoder.inverse_transform([true_label])[0]
            predicted_label_name = label_encoder.inverse_transform([predicted_class])[0]
            
            print(f"     Text {i+1}: {text[:50]}...")
            print(f"       True: {true_label_name}, Predicted: {predicted_label_name}")
            print(f"       Logits: {logits.numpy()}")
            print(f"       Probabilities: {probabilities.numpy()}")
            print(f"       Confidence: {confidence:.4f}")
            print()
    
    # 6. Check if the issue is in training
    print("6. Checking if issue is in training process...")
    print("   The model is randomly initialized, so it should give roughly 50/50 predictions")
    print("   If it's heavily biased before training, there might be a data preprocessing issue")
    print("   If it becomes biased after training, there's a training process issue")
    
    return model, tokenizer, label_encoder, balanced_df

if __name__ == "__main__":
    model, tokenizer, label_encoder, balanced_df = diagnose_training_issue()


