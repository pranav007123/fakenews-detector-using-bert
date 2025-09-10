import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from sklearn.preprocessing import LabelEncoder

# Load data
def load_data(file_path):
    df = pd.read_csv(file_path)
    texts = df['text'].astype(str).tolist()
    labels = df['label'].tolist()
    return texts, labels

# Custom Dataset
class NewsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, label_encoder, max_length=256):
        self.texts = texts
        self.labels = label_encoder.transform(labels)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        item = {key: val.squeeze(0) for key, val in encoding.items()}
        item['labels'] = torch.tensor(label, dtype=torch.long)
        return item

# Paths - use smaller dataset
data_dir = 'data'
train_path = os.path.join(data_dir, 'train_sample.csv')  # Use sample dataset
test_path = os.path.join(data_dir, 'test.csv')

# Load data
train_texts, train_labels = load_data(train_path)
test_texts, test_labels = load_data(test_path)

# Take a smaller test set too
test_texts = test_texts[:200]  # Only use 200 test samples
test_labels = test_labels[:200]

print(f"Training on {len(train_texts)} samples")
print(f"Testing on {len(test_texts)} samples")

# Encode labels
label_encoder = LabelEncoder()
label_encoder.fit(['fake', 'real'])

# Tokenizer and model
model_name = 'bert-base-uncased'
tokenizer = BertTokenizer.from_pretrained(model_name)

train_dataset = NewsDataset(train_texts, train_labels, tokenizer, label_encoder)
test_dataset = NewsDataset(test_texts, test_labels, tokenizer, label_encoder)

model = BertForSequenceClassification.from_pretrained(model_name, num_labels=2)

# Training arguments - faster training
training_args = TrainingArguments(
    output_dir='./results_fast',
    num_train_epochs=1,  # Only 1 epoch
    per_device_train_batch_size=16,  # Larger batch size
    per_device_eval_batch_size=16,
    logging_dir='./logs_fast',
    logging_steps=10,  # Log more frequently
    save_steps=100,  # Save more frequently
    eval_steps=100,
    save_total_limit=1,
    warmup_steps=50,  # Add warmup
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=1)
    accuracy = (preds == labels).mean()
    return {'accuracy': accuracy}

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics,
)

# Train
print("Starting training...")
trainer.train()

# Save model and tokenizer
save_dir = './saved_bert_model_fast'
os.makedirs(save_dir, exist_ok=True)
model.save_pretrained(save_dir)
tokenizer.save_pretrained(save_dir)

# Save label encoder
import pickle
with open(os.path.join(save_dir, 'label_encoder.pkl'), 'wb') as f:
    pickle.dump(label_encoder, f)

# --- Evaluate and print confusion matrix ---
from sklearn.metrics import confusion_matrix, classification_report
print("\n--- Evaluating on Test Set ---")
preds = []
model.eval()
with torch.no_grad():
    for text in test_texts:
        inputs = tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=256,
            return_tensors="pt"
        )
        outputs = model(**inputs)
        pred = torch.argmax(outputs.logits, dim=1).item()
        preds.append(pred)
# test_labels are strings, need to convert to int
label_map = {label: idx for idx, label in enumerate(label_encoder.classes_)}
test_labels_int = [label_map[label] for label in test_labels]
print("Confusion Matrix:")
print(confusion_matrix(test_labels_int, preds))
print("\nClassification Report:")
print(classification_report(test_labels_int, preds, target_names=label_encoder.classes_))

print('Fast training complete! Model saved in', save_dir) 