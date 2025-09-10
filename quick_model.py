import os
import pickle
from transformers import BertTokenizer, BertForSequenceClassification

# Create directory
os.makedirs('saved_bert_model_fast', exist_ok=True)

# Load and save model
print("Loading BERT model...")
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)

print("Saving model...")
model.save_pretrained('./saved_bert_model_fast')
tokenizer.save_pretrained('./saved_bert_model_fast')

# Create label encoder
label_map = {'fake': 0, 'real': 1}
with open('./saved_bert_model_fast/label_encoder.pkl', 'wb') as f:
    pickle.dump(label_map, f)

print("Model created successfully!")
print("Files created:")
for file in os.listdir('./saved_bert_model_fast'):
    print(f"  - {file}")
