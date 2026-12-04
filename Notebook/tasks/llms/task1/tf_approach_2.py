import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    TrainingArguments, 
    Trainer,
    EarlyStoppingCallback,
    DataCollatorWithPadding
)
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
import zipfile
import os
import re
import warnings
warnings.filterwarnings('ignore')

# ==================== CONFIGURATION ====================
MODEL_CONFIGS = {
    'MuRIL': 'google/muril-base-cased',
    'Bengali_SBERT': 'l3cube-pune/bengali-sentence-bert-nli',
}

# Training arguments
BASE_TRAIN_ARGS = {
    'num_train_epochs': 15,
    'per_device_train_batch_size': 16,
    'per_device_eval_batch_size': 16,
    'learning_rate': 2.25e-5,
    'weight_decay': 0.012,
    'warmup_steps': 500,
    'eval_strategy': 'epoch',
    'save_strategy': 'epoch',
    'logging_strategy': 'epoch',
    'load_best_model_at_end': True,
    'metric_for_best_model': 'eval_f1_macro',
    'greater_is_better': True,
    'seed': 13,
    'fp16': True,
    'report_to': 'none',
    'save_total_limit': 2,
    'logging_steps': 12,
    'dataloader_drop_last': False,
}

MAX_LENGTH = 150

# ==================== DATA HANDLING ====================
class BengaliHateDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=MAX_LENGTH):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_len,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def preprocess_text(text):
    """Basic Bengali text cleaning"""
    if pd.isna(text) or text is None:
        return ""
    text = str(text)
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def load_bengali_stopwords(stopwords_path):
    """Load Bengali stopwords from file"""
    try:
        with open(stopwords_path, 'r', encoding='utf-8') as f:
            stopwords = set([word.strip() for word in f.readlines() if word.strip()])
        return stopwords
    except:
        return set()

def load_data(train_path, valid_path, test_path):
    """Load and prepare datasets"""
    train_df = pd.read_csv(train_path)
    valid_df = pd.read_csv(valid_path)
    test_df = pd.read_csv(test_path)
    
    # Handle NaN values
    train_df['label'] = train_df['label'].fillna('None')
    valid_df['label'] = valid_df['label'].fillna('None')
    test_df['label'] = test_df['label'].fillna('None')
    
    train_df['marker_category'] = train_df['marker_category'].fillna('NONE')
    valid_df['marker_category'] = valid_df['marker_category'].fillna('NONE')
    test_df['marker_category'] = test_df['marker_category'].fillna('NONE')
    
    print("Training data shape:", train_df.shape)
    print("Validation data shape:", valid_df.shape)
    print("Test data shape:", test_df.shape)
    
    # Print class distribution
    print("\nLabel distribution in train:")
    print(train_df['label'].value_counts())
    print("\nMarker category distribution in train:")
    print(train_df['marker_category'].value_counts())
    
    return train_df, valid_df, test_df

# ==================== MODEL TRAINING ====================
def compute_metrics(eval_pred):
    """Compute metrics for multi-class classification"""
    predictions, labels = eval_pred
    # Get the predicted class (argmax) for multi-class
    predictions = np.argmax(predictions, axis=1)
    
    # Calculate metrics
    accuracy = accuracy_score(labels, predictions)
    f1_macro = f1_score(labels, predictions, average='macro', zero_division=0)
    f1_micro = f1_score(labels, predictions, average='micro', zero_division=0)
    f1_weighted = f1_score(labels, predictions, average='weighted', zero_division=0)
    
    return {
        'accuracy': accuracy,
        'f1_micro': f1_micro,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted
    }

def train_model(model_name, model_path, train_texts, train_labels, 
                val_texts, val_labels, test_texts, test_labels,
                target_name, label_encoder):
    """Train a single Transformer model for multi-class classification"""
    
    print(f"\n{'='*60}")
    print(f"Training {model_name} for {target_name}")
    print(f"{'='*60}")
    
    try:
        # Load tokenizer and model with specific configurations for different models
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        # Special handling for different model types
        model_kwargs = {
            'num_labels': len(label_encoder.classes_),
            'ignore_mismatched_sizes': True
        }
        
        # # For ModernBERT models, we might need different parameters
        # if 'ModernBERT' in model_name:
        #     model_kwargs['problem_type'] = 'single_label_classification'
        
        model = AutoModelForSequenceClassification.from_pretrained(
            model_path,
            **model_kwargs
        )
        
        # Create datasets
        train_dataset = BengaliHateDataset(train_texts, train_labels, tokenizer)
        val_dataset = BengaliHateDataset(val_texts, val_labels, tokenizer)
        test_dataset = BengaliHateDataset(test_texts, test_labels, tokenizer)
        
        # Create output directory
        output_dir = f'./results/{model_name}_{target_name}'
        os.makedirs(output_dir, exist_ok=True)
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            **BASE_TRAIN_ARGS
        )
        
        # Data collator
        data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
        
        # Trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            data_collator=data_collator,
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
        )
        
        # Train
        print("Starting training...")
        trainer.train()
        
        # Evaluate on test set
        print("Evaluating on test set...")
        test_results = trainer.predict(test_dataset)
        
        # Get predictions (argmax for multi-class)
        predictions = np.argmax(test_results.predictions, axis=1)
        
        # Convert back to labels
        predicted_labels = label_encoder.inverse_transform(predictions)
        true_labels = label_encoder.inverse_transform(test_labels)
        
        # Calculate metrics
        accuracy = accuracy_score(test_labels, predictions)
        f1_macro = f1_score(test_labels, predictions, average='macro', zero_division=0)
        f1_micro = f1_score(test_labels, predictions, average='micro', zero_division=0)
        f1_weighted = f1_score(test_labels, predictions, average='weighted', zero_division=0)
        
        print(f"\n{model_name} Performance on {target_name}:")
        print("-" * 50)
        print(f"Test Accuracy: {accuracy:.4f}")
        print(f"Test F1 (Micro): {f1_micro:.4f}")
        print(f"Test F1 (Macro): {f1_macro:.4f}")
        print(f"Test F1 (Weighted): {f1_weighted:.4f}")
        
        # Classification Report
        print("\nDetailed Classification Report:")
        print(classification_report(true_labels, predicted_labels, zero_division=0))
        
        # Confusion Matrix
        cm = confusion_matrix(test_labels, predictions)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=label_encoder.classes_,
                   yticklabels=label_encoder.classes_)
        plt.title(f'Confusion Matrix - {model_name}\n{target_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(f'{model_name}_{target_name}_confusion_matrix.png', dpi=300)
        plt.close()
        
        # Save training metrics
        with open(f'{model_name}_{target_name}_metrics.txt', 'w') as f:
            f.write(f"Model: {model_name}\n")
            f.write(f"Target: {target_name}\n")
            f.write(f"Test Accuracy: {accuracy:.4f}\n")
            f.write(f"Test F1 (Micro): {f1_micro:.4f}\n")
            f.write(f"Test F1 (Macro): {f1_macro:.4f}\n")
            f.write(f"Test F1 (Weighted): {f1_weighted:.4f}\n")
            f.write("\nClassification Report:\n")
            f.write(classification_report(true_labels, predicted_labels, zero_division=0))
        
        return model, tokenizer, predictions, predicted_labels, {
            'accuracy': accuracy,
            'f1_micro': f1_micro,
            'f1_macro': f1_macro,
            'f1_weighted': f1_weighted
        }
        
    except Exception as e:
        print(f"Error training {model_name} for {target_name}: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None, None, None

# ==================== MAIN EXECUTION ====================
def main():
    # File paths
    train_path = '/kaggle/input/datasets/cn-marker-extraction-data/markers_train.csv'
    valid_path = '/kaggle/input/datasets/cn-marker-extraction-data/markers_val.csv'
    test_path = '/kaggle/input/datasets/cn-marker-extraction-data/markers_test.csv'
    stopwords_path = '/kaggle/input/datasets/cn-marker-extraction-data/stopwords-bn.txt'
    
    # Load data
    print("Loading datasets...")
    train_df, valid_df, test_df = load_data(train_path, valid_path, test_path)
    
    # Load stopwords (optional)
    stopwords = load_bengali_stopwords(stopwords_path)
    print(f"\nLoaded {len(stopwords)} Bengali stopwords")
    
    # Preprocess texts
    print("\nPreprocessing texts...")
    train_df['processed_text'] = train_df['text'].apply(lambda x: preprocess_text(x))
    valid_df['processed_text'] = valid_df['text'].apply(lambda x: preprocess_text(x))
    test_df['processed_text'] = test_df['text'].apply(lambda x: preprocess_text(x))
    
    # Prepare for multi-class classification
    # For label column
    label_encoder = LabelEncoder()
    all_labels = pd.concat([train_df['label'], valid_df['label'], test_df['label']])
    label_encoder.fit(all_labels)
    
    train_label_encoded = label_encoder.transform(train_df['label'])
    valid_label_encoded = label_encoder.transform(valid_df['label'])
    test_label_encoded = label_encoder.transform(test_df['label'])
    
    print(f"\nLabel classes: {label_encoder.classes_}")
    print(f"Number of label classes: {len(label_encoder.classes_)}")
    
    # For marker_category
    marker_encoder = LabelEncoder()
    all_markers = pd.concat([train_df['marker_category'], valid_df['marker_category'], test_df['marker_category']])
    marker_encoder.fit(all_markers)
    
    train_marker_encoded = marker_encoder.transform(train_df['marker_category'])
    valid_marker_encoded = marker_encoder.transform(valid_df['marker_category'])
    test_marker_encoded = marker_encoder.transform(test_df['marker_category'])
    
    print(f"\nMarker classes: {marker_encoder.classes_}")
    print(f"Number of marker classes: {len(marker_encoder.classes_)}")
    
    # Training data
    train_texts = train_df['processed_text'].tolist()
    val_texts = valid_df['processed_text'].tolist()
    test_texts = test_df['processed_text'].tolist()
    
    # Train models for each target
    all_predictions = {}
    models_saved = []
    
    targets = [
        # ('label', train_label_encoded, valid_label_encoded, test_label_encoded, label_encoder),
        ('marker_category', train_marker_encoded, valid_marker_encoded, test_marker_encoded, marker_encoder)
    ]
    
    for target_name, train_lbl, val_lbl, test_lbl, encoder in targets:
        print(f"\n{'#'*60}")
        print(f"TRAINING FOR TARGET: {target_name.upper()}")
        print(f"{'#'*60}")
        
        predictions = {}
        
        for model_name, model_path in MODEL_CONFIGS.items():
            # Skip problematic models if they fail
            try:
                model, tokenizer, preds, pred_labels, metrics = train_model(
                    model_name, model_path,
                    train_texts, train_lbl,
                    val_texts, val_lbl,
                    test_texts, test_lbl,
                    target_name, encoder
                )
                
                if model is not None:
                    # Save model
                    model_dir = f'./saved_models/{model_name}_{target_name}'
                    os.makedirs(model_dir, exist_ok=True)
                    model.save_pretrained(model_dir)
                    tokenizer.save_pretrained(model_dir)
                    
                    # Store predictions
                    predictions[model_name] = {
                        'predictions': preds,
                        'predicted_labels': pred_labels,
                        'metrics': metrics,
                        'model_dir': model_dir
                    }
                    
                    models_saved.append(f'{model_name}_{target_name}')
                    print(f"✓ Successfully trained and saved {model_name} for {target_name}")
                else:
                    print(f"✗ Failed to train {model_name} for {target_name}")
                    continue
                    
            except Exception as e:
                print(f"✗ Error with {model_name} for {target_name}: {e}")
                continue
        
        all_predictions[target_name] = predictions
    
    # Save predictions
    print("\n" + "="*60)
    print("SAVING PREDICTIONS")
    print("="*60)
    
    os.makedirs('predictions', exist_ok=True)
    
    for target_name, predictions_dict in all_predictions.items():
        for model_name, pred_data in predictions_dict.items():
            pred_labels = pred_data['predicted_labels']
            
            # Create DataFrame
            pred_df = test_df[['id', 'text']].copy()
            pred_df[f'{target_name}_predicted'] = pred_labels
            
            # Add actual labels if available
            if target_name in test_df.columns:
                pred_df[f'actual_{target_name}'] = test_df[target_name]
            
            csv_path = f'predictions/{model_name}_{target_name}_predictions.csv'
            pred_df.to_csv(csv_path, index=False)
            print(f"Saved: {csv_path}")
    
    # Create zip file
    if len(models_saved) > 0:
        print("\nCreating zip file...")
        with zipfile.ZipFile('transformer_predictions.zip', 'w') as zipf:
            for file in os.listdir('predictions'):
                zipf.write(f'predictions/{file}', file)
            # Also add metrics files and confusion matrices
            for file in os.listdir('.'):
                if file.endswith('_metrics.txt') or file.endswith('_confusion_matrix.png'):
                    zipf.write(file)
        print("Created: transformer_predictions.zip")
        
        # Summary
        print("\n" + "="*60)
        print("TRAINING COMPLETE!")
        print("="*60)
        print(f"✅ Models successfully trained: {len(models_saved)}")
        print(f"📊 Models saved: {models_saved}")
        print("📁 Predictions saved in 'transformer_predictions.zip'")
        print("📈 Metrics saved in individual *_metrics.txt files")
        print("📊 Confusion matrices saved as PNG files")
    else:
        print("\n" + "="*60)
        print("TRAINING COMPLETE - BUT NO MODELS WERE SUCCESSFUL")
        print("="*60)

if __name__ == "__main__":
    main()