# 🔍 Fake News Detector using BERT

A machine learning web application that uses BERT (Bidirectional Encoder Representations from Transformers) to classify news articles as real or fake.

## 📋 Project Overview

This project implements a fake news detection system using:
- **BERT Model**: Pre-trained transformer model fine-tuned for text classification
- **Web Interface**: Streamlit-based user-friendly application
- **Dataset**: Large collection of labeled news articles (real vs fake)

## 🚀 Features

- **Real-time Analysis**: Instant classification of news articles
- **Confidence Scores**: Shows prediction confidence percentage
- **User-friendly Interface**: Clean, modern web interface
- **High Accuracy**: Trained on extensive dataset
- **Easy to Use**: Simple text input or URL input

## 📁 Project Structure

```
fakenews-detector/
│
├── data/
│   ├── Fake.csv              # Original fake news dataset
│   ├── True.csv              # Original real news dataset
│   ├── dataset.csv           # Combined dataset
│   ├── train.csv             # Training data
│   └── test.csv              # Test data
│
├── model/
│   ├── train.py              # Main training script
│   ├── train_fast.py         # Fast training script (smaller dataset)
│   └── saved_bert_model/     # Trained model files
│
├── app.py                    # Streamlit web application
├── prepare_dataset.py        # Dataset preparation script
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## 🛠️ Installation & Setup

### 1. Install Dependencies

```bash
py -m pip install -r requirements.txt
```

### 2. Prepare Dataset

```bash
py prepare_dataset.py
```

This will:
- Combine Fake.csv and True.csv
- Add labels (fake/real)
- Split into train/test sets
- Save processed files in data/ folder

### 3. Train the Model

**Option A: Full Training (Recommended)**
```bash
py model/train.py
```
*Note: This may take several hours depending on your hardware*

**Option B: Fast Training (For Testing)**
```bash
py model/train_fast.py
```
*Uses smaller dataset for quicker results*

### 4. Run the Web Application

```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

## 🎯 How to Use

1. **Open the Web App**: Run `streamlit run app.py`
2. **Enter News Content**: Paste news text or enter a URL
3. **Click Analyze**: Get instant prediction (Real/Fake)
4. **View Results**: See prediction with confidence score

## 🔧 Technical Details

### Model Architecture
- **Base Model**: BERT (bert-base-uncased)
- **Task**: Binary Classification (Real vs Fake)
- **Input**: Text (max 256 tokens)
- **Output**: Prediction + Confidence Score

### Training Parameters
- **Epochs**: 2 (full training) / 1 (fast training)
- **Batch Size**: 8 (full) / 16 (fast)
- **Learning Rate**: Default BERT learning rate
- **Optimizer**: AdamW

### Dataset
- **Source**: IEEE DataPort Fake News Dataset
- **Size**: ~40,000 articles
- **Split**: 80% training, 20% testing
- **Balance**: Equal distribution of real/fake news

## 📊 Performance

The model typically achieves:
- **Accuracy**: 85-95% on test set
- **Training Time**: 2-20 hours (depending on hardware)
- **Inference Time**: <1 second per prediction

## ⚠️ Important Notes

- **AI Prediction Only**: This tool provides AI-based predictions, not definitive fact-checking
- **Verify Sources**: Always cross-reference with reliable news sources
- **Educational Purpose**: Built for research and educational purposes
- **Model Limitations**: Performance depends on training data quality

## 🛠️ Customization

### Modify Training Parameters
Edit `model/train.py`:
```python
training_args = TrainingArguments(
    num_train_epochs=3,        # Change epochs
    per_device_train_batch_size=16,  # Change batch size
    # ... other parameters
)
```

### Add New Features
- Modify `app.py` for UI changes
- Add data preprocessing in `prepare_dataset.py`
- Implement additional models in `model/` folder

## 🐛 Troubleshooting

### Common Issues

1. **"Python not found"**
   - Use `py` instead of `python` on Windows
   - Install Python from python.org

2. **"CUDA out of memory"**
   - Reduce batch size in training arguments
   - Use CPU training (slower but works)

3. **"Model not found"**
   - Ensure training completed successfully
   - Check `saved_bert_model/` folder exists

4. **"Package not found"**
   - Run: `py -m pip install -r requirements.txt`
   - Install packages individually if needed

## 📈 Future Enhancements

- [ ] Multi-language support
- [ ] Real-time news scraping
- [ ] Confidence threshold adjustment
- [ ] Model ensemble methods
- [ ] API endpoint for integration
- [ ] Mobile app version

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is for educational purposes. Please respect the original dataset licenses.

## 🙏 Acknowledgments

- **BERT Model**: Google Research
- **Transformers Library**: Hugging Face
- **Streamlit**: Streamlit Inc.
- **Dataset**: IEEE DataPort

---

**Built with ❤️ for combating misinformation** 