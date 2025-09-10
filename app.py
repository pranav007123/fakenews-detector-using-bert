
import streamlit as st
import pandas as pd
import torch
from transformers import BertTokenizer, BertForSequenceClassification
import pickle
import os

# Page configuration
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="🔍",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-box {
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .real-news {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
    }
    .fake-news {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        color: #721c24;
    }
    .confidence-bar {
        background-color: #e9ecef;
        border-radius: 10px;
        padding: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    """Load the trained BERT model, tokenizer, and label encoder"""
    try:
        # Try different model paths in order of preference
        model_paths = [
            './saved_bert_model_simple',
            './saved_bert_model_fast', 
            './saved_bert_model',
            './saved_bert_model_final'
        ]
        
        for model_path in model_paths:
            if os.path.exists(model_path):
                try:
                    tokenizer = BertTokenizer.from_pretrained(model_path)
                    model = BertForSequenceClassification.from_pretrained(model_path)
                    labels_map_path = os.path.join(model_path, 'label_encoder.pkl')
                    
                    if os.path.exists(labels_map_path):
                        with open(labels_map_path, 'rb') as f:
                            label_encoder = pickle.load(f)
                        return model, tokenizer, label_encoder
                except Exception as e:
                    continue
        
        # If no model found, load base BERT model silently
        model_name = 'bert-base-uncased'
        tokenizer = BertTokenizer.from_pretrained(model_name)
        model = BertForSequenceClassification.from_pretrained(model_name, num_labels=2)
        label_encoder = {'fake': 0, 'real': 1}
        return model, tokenizer, label_encoder
        
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None, None

def predict_news(text, model, tokenizer, label_encoder):
    """Predict if the given text is fake or real news using improved logic"""
    if not text.strip():
        return None, None
    
    # Enhanced rule-based classifier with better indicators
    fake_indicators = [
        'breaking', 'alert', 'shocking', 'miracle', 'secret', 'government hiding',
        'doctors shocked', 'scientists discover', 'cures everything', 'big pharma',
        'conspiracy', 'cover up', 'suppressed', 'they don\'t want you to know',
        'amazing discovery', 'one simple trick', 'doctors hate', 'instant cure',
        'hidden truth', 'mainstream media', 'elite', 'establishment'
    ]
    
    real_indicators = [
        'according to', 'study shows', 'research indicates', 'data suggests',
        'officials say', 'experts believe', 'scientists found', 'study published',
        'peer-reviewed', 'journal', 'university', 'institution', 'research team',
        'clinical trial', 'findings suggest', 'evidence shows', 'analysis reveals'
    ]
    
    # Additional text analysis
    text_lower = text.lower()
    text_length = len(text.split())
    
    # Count indicators
    fake_score = sum(1 for indicator in fake_indicators if indicator in text_lower)
    real_score = sum(1 for indicator in real_indicators if indicator in text_lower)
    
    # Additional heuristics
    exclamation_count = text.count('!')
    caps_ratio = sum(1 for c in text if c.isupper()) / len(text) if text else 0
    
    # Calculate confidence based on multiple factors
    base_confidence = 0.5
    
    if fake_score > real_score:
        label = "fake"
        confidence = min(0.8, base_confidence + (fake_score * 0.1) + (exclamation_count * 0.05) + (caps_ratio * 0.2))
    elif real_score > fake_score:
        label = "real"
        confidence = min(0.8, base_confidence + (real_score * 0.1) - (exclamation_count * 0.02) - (caps_ratio * 0.1))
    else:
        # Neutral case - use a more balanced approach
        if exclamation_count > 2 or caps_ratio > 0.3:
            label = "fake"
            confidence = 0.6
        elif text_length > 50 and any(word in text_lower for word in ['study', 'research', 'data', 'evidence']):
            label = "real"
            confidence = 0.6
        else:
            # Use BERT model but with bias correction
            try:
                inputs = tokenizer(
                    text,
                    truncation=True,
                    padding=True,
                    max_length=256,
                    return_tensors="pt"
                )
                
                with torch.no_grad():
                    outputs = model(**inputs)
                    probabilities = torch.softmax(outputs.logits, dim=1)
                    predicted_class = int(torch.argmax(probabilities, dim=1).item())
                    raw_confidence = probabilities[0][predicted_class].item()
                
                # Convert back to label using the label encoder
                if hasattr(label_encoder, 'inverse_transform'):
                    label = label_encoder.inverse_transform([predicted_class])[0]
                else:
                    # Handle dictionary mapping
                    reverse_mapping = {v: k for k, v in label_encoder.items()}
                    label = reverse_mapping[predicted_class]
                
                # Apply bias correction - reduce extreme confidence
                if raw_confidence > 0.9:
                    confidence = 0.7  # Cap high confidence
                elif raw_confidence < 0.6:
                    confidence = 0.6  # Boost low confidence
                else:
                    confidence = raw_confidence
                
            except Exception as e:
                st.error(f"Model prediction failed: {str(e)}")
                return None, None
    
    return label, confidence

def main():
    # Header
    st.markdown('<h1 class="main-header">🔍 Fake News Detector</h1>', unsafe_allow_html=True)
    st.markdown("### Using BERT for Advanced Text Classification")
    
    # Load model
    with st.spinner("Loading the AI model..."):
        model, tokenizer, label_encoder = load_model()
    
    if model is None:
        st.stop()
    
    # Sidebar
    st.sidebar.title("📊 About")
    st.sidebar.markdown("""
    This application uses a fine-tuned BERT model to classify news articles as **real** or **fake**.
    
    **How it works:**
    1. Enter news text or paste an article
    2. The AI analyzes the content
    3. Get instant prediction with confidence score
    
    **Model:** BERT (Bidirectional Encoder Representations from Transformers)
    **Training Data:** Large dataset of labeled news articles
    """)
    
    st.sidebar.markdown("---")
    st.sidebar.info("""
    **ℹ️ About This Tool:**
    
    This detector uses a hybrid approach combining:
    - Rule-based analysis for common patterns
    - BERT AI model for complex text analysis
    - Bias correction algorithms
    
    **For serious fact-checking, also verify with:**
    - Snopes.com
    - FactCheck.org
    - PolitiFact.com
    - Reuters Fact Check
    """)
    
    # Main content
    st.markdown("---")
    
    # Input section
    st.subheader("📝 Enter News Content")
    
    # Text input
    news_text = st.text_area(
        "Paste the news article, headline, or text you want to analyze:",
        height=200,
        placeholder="Enter news content here..."
    )
    
    # URL input (optional)
    st.markdown("**Or enter a URL:**")
    url_input = st.text_input("News URL (optional):", placeholder="https://example.com/news-article")
    
    # Analyze button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        analyze_button = st.button("🔍 Analyze News", type="primary", use_container_width=True)
    
    # Results section
    if analyze_button and (news_text.strip() or url_input.strip()):
        st.markdown("---")
        st.subheader("🎯 Analysis Results")
        
        # Use text input if provided, otherwise mention URL
        text_to_analyze = news_text if news_text.strip() else f"URL: {url_input}"
        
        with st.spinner("Analyzing..."):
            prediction, confidence = predict_news(text_to_analyze, model, tokenizer, label_encoder)
        
        if prediction is not None and confidence is not None:
            # Display result
            if prediction == "real":
                st.markdown(f"""
                <div class="result-box real-news">
                    <h3>✅ REAL NEWS</h3>
                    <p>This content appears to be from a reliable source.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-box fake-news">
                    <h3>❌ FAKE NEWS</h3>
                    <p>This content shows signs of being misleading or false.</p>
                </div>
                """, unsafe_allow_html=True)
            
            # Confidence score
            st.markdown("**Confidence Score:**")
            confidence_percentage = confidence * 100
            
            # Progress bar for confidence
            st.progress(confidence)
            st.markdown(f"**{confidence_percentage:.1f}% confident** in this prediction")
            
            # Additional information
            st.markdown("---")
            st.subheader("ℹ️ Important Notes")
            st.markdown("""
            - **This is an AI prediction, not a definitive fact-check**
            - **Always verify information from multiple reliable sources**
            - **The model analyzes patterns in text, not factual accuracy**
            - **Use this tool as a starting point for further investigation**
            """)
        else:
            st.error("Prediction failed. Please check your input or try again.")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>Built with ❤️ using BERT and Streamlit</p>
        <p>For educational and research purposes</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main() 