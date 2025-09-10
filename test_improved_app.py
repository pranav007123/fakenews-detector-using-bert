#!/usr/bin/env python3
"""
Test the improved prediction function
"""

import sys
import os
sys.path.append('.')

# Mock streamlit for testing
class MockStreamlit:
    def warning(self, msg): print(f"WARNING: {msg}")
    def error(self, msg): print(f"ERROR: {msg}")
    def info(self, msg): print(f"INFO: {msg}")
    def success(self, msg): print(f"SUCCESS: {msg}")

# Mock st for testing
st = MockStreamlit()

# Import the prediction function
from app import predict_news, load_model

def test_predictions():
    print("=" * 60)
    print("TESTING IMPROVED FAKE NEWS DETECTOR")
    print("=" * 60)
    
    # Load model
    print("\n1. Loading model...")
    model, tokenizer, label_encoder = load_model()
    
    if model is None:
        print("❌ Failed to load model")
        return False
    
    print("✓ Model loaded successfully")
    
    # Test cases
    test_cases = [
        {
            "text": "This is a normal news article about technology and science.",
            "expected": "real",
            "description": "Normal news article"
        },
        {
            "text": "BREAKING: Scientists discover miracle cure that cures everything!",
            "expected": "fake", 
            "description": "Sensationalist fake news"
        },
        {
            "text": "According to a study published in Nature, researchers found new evidence of climate change.",
            "expected": "real",
            "description": "Academic/scientific news"
        },
        {
            "text": "ALERT: Government hiding secret alien technology from public!",
            "expected": "fake",
            "description": "Conspiracy theory"
        },
        {
            "text": "The weather today is sunny and warm with temperatures reaching 75°F.",
            "expected": "real",
            "description": "Weather report"
        },
        {
            "text": "Doctors HATE this one simple trick! AMAZING discovery cures everything!",
            "expected": "fake",
            "description": "Clickbait fake news"
        }
    ]
    
    print(f"\n2. Testing {len(test_cases)} cases...")
    print("-" * 60)
    
    correct_predictions = 0
    total_predictions = len(test_cases)
    
    for i, case in enumerate(test_cases, 1):
        print(f"\nTest {i}: {case['description']}")
        print(f"Text: {case['text'][:60]}...")
        
        try:
            label, confidence = predict_news(case['text'], model, tokenizer, label_encoder)
            
            if label is not None:
                is_correct = label == case['expected']
                status = "✓" if is_correct else "✗"
                
                print(f"Predicted: {label} (confidence: {confidence:.3f})")
                print(f"Expected: {case['expected']}")
                print(f"Result: {status} {'CORRECT' if is_correct else 'INCORRECT'}")
                
                if is_correct:
                    correct_predictions += 1
            else:
                print("❌ Prediction failed")
                
        except Exception as e:
            print(f"❌ Error: {str(e)}")
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST RESULTS SUMMARY")
    print("=" * 60)
    print(f"Total tests: {total_predictions}")
    print(f"Correct predictions: {correct_predictions}")
    print(f"Accuracy: {correct_predictions/total_predictions*100:.1f}%")
    
    if correct_predictions >= total_predictions * 0.7:  # 70% threshold
        print("🎉 SUCCESS: Model is working well!")
        return True
    else:
        print("⚠️  WARNING: Model needs improvement")
        return False

if __name__ == "__main__":
    success = test_predictions()
    sys.exit(0 if success else 1)
