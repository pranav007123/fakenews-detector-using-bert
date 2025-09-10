import torch
from transformers import BertTokenizer, BertForSequenceClassification
from sklearn.preprocessing import LabelEncoder
import pickle
import os

def test_model():
    # Load the model
    model_path = './saved_bert_model'
    tokenizer = BertTokenizer.from_pretrained(model_path)
    model = BertForSequenceClassification.from_pretrained(model_path)
    
    # Load label encoder
    with open(os.path.join(model_path, 'label_encoder.pkl'), 'rb') as f:
        label_encoder = pickle.load(f)
    
    print("Label encoder classes:", label_encoder.classes_)
    
    # Test texts
    test_texts = [
        "NASA confirms water on Mars. Scientists discover evidence of liquid water flowing on the surface of Mars.",
        "Breaking: Scientists discover new species of dinosaur in Argentina. Fossil remains found in Patagonia.",
        "Celebrity claims miracle cure for cancer. This amazing treatment will cure all diseases instantly!",
        "Government announces new education policy. Ministry of Education introduces comprehensive reforms.",
        "Aliens built the pyramids, experts say. Ancient astronauts visited Earth thousands of years ago."
    ]
    
    print("\n" + "="*60)
    print("MODEL TESTING RESULTS")
    print("="*60)
    
    for i, text in enumerate(test_texts, 1):
        # Tokenize
        inputs = tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=256,
            return_tensors="pt"
        )
        
        # Get prediction
        with torch.no_grad():
            outputs = model(**inputs)
            probabilities = torch.softmax(outputs.logits, dim=1)
            predicted_class = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0][predicted_class].item()
        
        # Convert back to label
        label = label_encoder.inverse_transform([predicted_class])[0]
        
        print(f"\nTest {i}:")
        print(f"Text: {text[:100]}...")
        print(f"Prediction: {label.upper()}")
        print(f"Confidence: {confidence:.3f}")
        print(f"All probabilities: {probabilities[0].tolist()}")
        
        # Expected classification
        expected = "REAL" if i <= 3 else "FAKE"
        print(f"Expected: {expected}")
        print(f"Correct: {'✅' if label.upper() == expected else '❌'}")

if __name__ == "__main__":
    test_model() 