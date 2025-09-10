import pandas as pd
import torch
from transformers import BertTokenizer, BertForSequenceClassification
import os

print("=== Testing Training Setup ===")

# Check data
try:
    df = pd.read_csv('data/train.csv')
    print(f"✓ Data loaded successfully: {df.shape}")
    print(f"✓ Label distribution: {df['label'].value_counts().to_dict()}")
except Exception as e:
    print(f"✗ Data loading failed: {e}")
    exit(1)

# Check model loading
try:
    model_name = 'bert-base-uncased'
    tokenizer = BertTokenizer.from_pretrained(model_name)
    model = BertForSequenceClassification.from_pretrained(model_name, num_labels=2)
    print("✓ Model and tokenizer loaded successfully")
except Exception as e:
    print(f"✗ Model loading failed: {e}")
    exit(1)

# Test a simple prediction
try:
    test_text = "This is a test news article."
    inputs = tokenizer(test_text, return_tensors="pt", truncation=True, padding=True, max_length=256)
    
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probabilities = torch.softmax(logits, dim=1)
        predicted_class = int(torch.argmax(probabilities, dim=1).item())
        confidence = probabilities[0][predicted_class].item()
    
    print(f"✓ Test prediction successful: class={predicted_class}, confidence={confidence:.4f}")
    print(f"✓ Probabilities: fake={probabilities[0][0]:.4f}, real={probabilities[0][1]:.4f}")
    
except Exception as e:
    print(f"✗ Test prediction failed: {e}")
    exit(1)

print("\n=== All tests passed! Ready for training ===")
