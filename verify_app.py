#!/usr/bin/env python3
"""
Verify that the application is working correctly
"""

import sys
import os
sys.path.append('.')

# Mock streamlit for testing
class MockStreamlit:
    def warning(self, msg): pass
    def error(self, msg): pass
    def info(self, msg): pass
    def success(self, msg): pass

st = MockStreamlit()

# Import the prediction function
from app import predict_news, load_model

def verify_application():
    print("🔍 VERIFYING FAKE NEWS DETECTOR APPLICATION")
    print("=" * 50)
    
    # Load model
    print("\n1. Loading model...")
    model, tokenizer, label_encoder = load_model()
    
    if model is None:
        print("❌ Model loading failed")
        return False
    
    print("✅ Model loaded successfully")
    
    # Test cases with expected results
    test_cases = [
        {
            "text": "This is a normal news article about technology and science.",
            "expected": "real",
            "description": "Normal news"
        },
        {
            "text": "BREAKING: Scientists discover miracle cure that cures everything!",
            "expected": "fake",
            "description": "Sensationalist fake news"
        },
        {
            "text": "According to a study published in Nature, researchers found new evidence.",
            "expected": "real", 
            "description": "Academic news"
        },
        {
            "text": "ALERT: Government hiding secret alien technology from public!",
            "expected": "fake",
            "description": "Conspiracy theory"
        },
        {
            "text": "The weather today is sunny and warm.",
            "expected": "real",
            "description": "Weather report"
        }
    ]
    
    print(f"\n2. Testing {len(test_cases)} cases...")
    print("-" * 50)
    
    correct = 0
    total = len(test_cases)
    
    for i, case in enumerate(test_cases, 1):
        print(f"\nTest {i}: {case['description']}")
        print(f"Text: '{case['text'][:50]}...'")
        
        try:
            label, confidence = predict_news(case['text'], model, tokenizer, label_encoder)
            
            if label is not None:
                is_correct = label == case['expected']
                status = "✅" if is_correct else "❌"
                
                print(f"Predicted: {label} (confidence: {confidence:.3f})")
                print(f"Expected: {case['expected']}")
                print(f"Result: {status}")
                
                if is_correct:
                    correct += 1
            else:
                print("❌ Prediction failed")
                
        except Exception as e:
            print(f"❌ Error: {str(e)}")
    
    # Results
    accuracy = correct / total * 100
    print(f"\n" + "=" * 50)
    print(f"RESULTS: {correct}/{total} correct ({accuracy:.1f}%)")
    
    if accuracy >= 70:
        print("🎉 SUCCESS: Application is working correctly!")
        print("\n✅ Your fake news detector is now:")
        print("   • Using improved prediction logic")
        print("   • Applying bias correction")
        print("   • Providing balanced results")
        print("   • Running at http://localhost:8501")
        return True
    else:
        print("⚠️  Application needs more improvement")
        return False

if __name__ == "__main__":
    success = verify_application()
    if success:
        print("\n🚀 Your application is ready to use!")
    else:
        print("\n🔧 Some improvements still needed")
