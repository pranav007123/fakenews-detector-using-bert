import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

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

# Paths
data_dir = 'data'
train_path = os.path.join(data_dir, 'train.csv')
test_path = os.path.join(data_dir, 'test.csv')

# Load data
print("Loading data...")
train_texts, train_labels = load_data(train_path)
test_texts, test_labels = load_data(test_path)

# Take a smaller subset for faster training and better balance
print(f"Original training samples: {len(train_texts)}")
print(f"Original test samples: {len(test_texts)}")

# Balance the dataset - take equal numbers of real and fake
real_indices = [i for i, label in enumerate(train_labels) if label == 'real']
fake_indices = [i for i, label in enumerate(train_labels) if label == 'fake']

# Take 2000 samples from each class for balanced training
n_samples = min(2000, len(real_indices), len(fake_indices))
balanced_real_indices = real_indices[:n_samples]
balanced_fake_indices = fake_indices[:n_samples]

balanced_indices = balanced_real_indices + balanced_fake_indices
import random
random.shuffle(balanced_indices)

train_texts = [train_texts[i] for i in balanced_indices]
train_labels = [train_labels[i] for i in balanced_indices]

# Take smaller test set
test_texts = test_texts[:500]
test_labels = test_labels[:500]

print(f"Balanced training samples: {len(train_texts)}")
print(f"Test samples: {len(test_texts)}")
print(f"Real samples in training: {train_labels.count('real')}")
print(f"Fake samples in training: {train_labels.count('fake')}")

# Encode labels
label_encoder = LabelEncoder()
label_encoder.fit(['fake', 'real'])
print(f"Label encoder classes: {label_encoder.classes_}")

# Tokenizer and model
model_name = 'bert-base-uncased'
tokenizer = BertTokenizer.from_pretrained(model_name)

train_dataset = NewsDataset(train_texts, train_labels, tokenizer, label_encoder)
test_dataset = NewsDataset(test_texts, test_labels, tokenizer, label_encoder)

model = BertForSequenceClassification.from_pretrained(model_name, num_labels=2)

# Training arguments - fixed parameters
training_args = TrainingArguments(
    output_dir='./results_fixed',
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    save_steps=100,
    eval_steps=100,
    logging_dir='./logs_fixed',
    logging_steps=50,
    save_total_limit=2,
    warmup_steps=100,
    learning_rate=2e-5,
    weight_decay=0.01,
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=1)
    accuracy = (preds == labels).mean()
    return {'eval_accuracy': accuracy}

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics,
)

# Train
print("Starting fixed training...")
trainer.train()

# Evaluate
print("Evaluating model...")
eval_results = trainer.evaluate()
print(f"Final evaluation results: {eval_results}")

# Save model and tokenizer
save_dir = './saved_bert_model_fixed'
os.makedirs(save_dir, exist_ok=True)
model.save_pretrained(save_dir)
tokenizer.save_pretrained(save_dir)

# Save label encoder
import pickle
with open(os.path.join(save_dir, 'label_encoder.pkl'), 'wb') as f:
    pickle.dump(label_encoder, f)

print('Fixed training complete! Model saved in', save_dir)
print(f"Label encoder classes: {label_encoder.classes_}") 