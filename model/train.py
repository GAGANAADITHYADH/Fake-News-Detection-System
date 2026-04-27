"""
Train/Fine-tune Fake News Detection Model
Supports: English, Sinhala, Tamil
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer
)
import torch
from torch.utils.data import Dataset
import os

# ─── CONFIG ───────────────────────────────────────────
MODEL_NAME = "bert-base-multilingual-cased"  # supports Sinhala, Tamil, English
OUTPUT_DIR = "./trained_model"
NUM_LABELS = 2  # 0=REAL, 1=FAKE
BATCH_SIZE = 16
EPOCHS = 3
MAX_LENGTH = 256
# ──────────────────────────────────────────────────────

class NewsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=MAX_LENGTH):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding='max_length',
            max_length=self.max_len,
            return_tensors='pt'
        )
        return {
            'input_ids': enc['input_ids'].squeeze(),
            'attention_mask': enc['attention_mask'].squeeze(),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }


def load_sample_data():
    """
    Load and prepare training data.
    Replace this with your actual dataset.
    Expected CSV columns: 'text', 'label' (0=real, 1=fake)
    """
    # Sample training data (replace with real dataset)
    data = {
        'text': [
            # FAKE news examples
            "SHOCKING!!! Government hiding truth about vaccines!! SHARE NOW before they delete!!!",
            "Scientists EXPOSED!! 5G towers cause cancer, they don't want you to know!!",
            "BREAKING: Unnamed sources reveal president secretly working with enemies! URGENT!!",
            "Wake up people! The mainstream media is lying about everything! Hidden truth exposed!",
            "You won't believe what they found!! SHOCKING discovery doctors hate!! Share immediately!!",
            "Forward this to everyone!! The government is coming for us!! URGENT!!!",
            "බොරු ආණ්ඩුව රහස් ලෙස කටයුතු කරනවා! දැනගන්න! Share කරන්න!",
            "பொய்யான செய்தி! அரசாங்கம் மறைக்கிறது! இதை பகிருங்கள்!",
            
            # REAL news examples  
            "According to the Central Bank, inflation fell to 4.2% in March based on official CPI data.",
            "Researchers at University of Colombo published findings in the Journal of Climate Science.",
            "The Ministry of Health confirmed that 2.3 million doses were administered last month.",
            "A study published in the Lancet found that the vaccine has 94% efficacy in clinical trials.",
            "Official statistics show GDP grew by 2.1% in Q3 2024, according to the Department of Census.",
            "The Supreme Court issued a ruling on Monday regarding the constitutional petition filed in January.",
            "ශ්‍රී ලංකා මහ බැංකුව පත්‍ර නිකුත් කරන ලදී. නිල දත්ත අනුව...",
            "இலங்கை மத்திய வங்கி அதிகாரப்பூர்வ அறிக்கையின்படி...",
        ],
        'label': [1,1,1,1,1,1,1,1, 0,0,0,0,0,0,0,0]
    }
    
    df = pd.DataFrame(data)
    
    # Try loading real dataset if available
    for dataset_path in ['./data/fake_news_sinhala.csv', './data/fake_news_english.csv', './data/fake_news_tamil.csv']:
        if os.path.exists(dataset_path):
            external_df = pd.read_csv(dataset_path)
            if 'text' in external_df.columns and 'label' in external_df.columns:
                df = pd.concat([df, external_df[['text','label']]], ignore_index=True)
                print(f"Loaded {len(external_df)} samples from {dataset_path}")
    
    print(f"Total training samples: {len(df)}")
    print(f"Fake: {df['label'].sum()}, Real: {len(df) - df['label'].sum()}")
    return df


def train():
    """Main training function"""
    print("=" * 60)
    print("AI Fake News Detector — Model Training")
    print("=" * 60)
    
    # Load data
    df = load_sample_data()
    df = df.dropna(subset=['text', 'label'])
    df['label'] = df['label'].astype(int)
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        df['text'].tolist(),
        df['label'].tolist(),
        test_size=0.2,
        random_state=42,
        stratify=df['label']
    )
    
    print(f"\nTraining samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    
    # Tokenizer & Model
    print(f"\nLoading tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=NUM_LABELS)
    
    # Datasets
    train_dataset = NewsDataset(X_train, y_train, tokenizer)
    test_dataset = NewsDataset(X_test, y_test, tokenizer)
    
    # Training args
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        warmup_steps=100,
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=10,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        report_to="none",
    )
    
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        return {"accuracy": accuracy_score(labels, predictions)}
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )
    
    print("\nStarting training...")
    trainer.train()
    
    # Evaluate
    print("\nEvaluating model...")
    predictions = trainer.predict(test_dataset)
    pred_labels = np.argmax(predictions.predictions, axis=-1)
    
    print("\n" + "=" * 60)
    print("CLASSIFICATION REPORT:")
    print(classification_report(y_test, pred_labels, target_names=['Real', 'Fake']))
    
    # Save
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"\nModel saved to: {OUTPUT_DIR}")
    print("Training complete! ✅")


if __name__ == "__main__":
    train()
