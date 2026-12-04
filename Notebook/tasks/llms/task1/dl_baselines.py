import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re
import os
import warnings
import pickle
from sklearn.model_selection import train_test_split
from scipy.sparse import csr_matrix
import zipfile
warnings.filterwarnings('ignore')

# Random seeds for reproducibility
np.random.seed(21)
tf.random.set_seed(21)

# Load Bengali stopwords
def load_bengali_stopwords(stopwords_path):
    """Load Bengali stopwords from file"""
    try:
        with open(stopwords_path, 'r', encoding='utf-8') as f:
            stopwords = set([word.strip() for word in f.readlines() if word.strip()])
        return stopwords
    except:
        # If file not found, create a basic set of Bengali stopwords
        print("Stopwords file not found. Using default Bengali stopwords.")
        return set(['এবং', 'ও', 'আছে', 'আমি', 'তুই', 'তুমি', 'আপনি', 'সে', 'তার', 'তারা', 
                   'আমাদের', 'তাদের', 'তো', 'যে', 'কি', 'কী', 'না', 'হয়', 'হওয়া', 'হতে',
                   'থেকে', 'জন্য', 'সহ', 'সাথে', 'পর্যন্ত', 'মতো', 'সম্পর্কে', 'বলে'])

# Text preprocessing function
def preprocess_text(text, stopwords):
    """Preprocess Bengali text with stopword removal"""
    if pd.isna(text) or text is None:
        return ""
    
    text = str(text)
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    # Remove emojis and special characters
    text = re.sub(r'[^ঀ-৿a-zA-Z\s]', ' ', text)
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    # Remove stopwords
    words = text.split()
    words = [word for word in words if word.lower() not in stopwords]
    return ' '.join(words)

# Load datasets
def load_data(train_path, valid_path, test_path):
    """Load train, validation and test datasets"""
    train_df = pd.read_csv(train_path)
    valid_df = pd.read_csv(valid_path)
    test_df = pd.read_csv(test_path)
    
    # Handle NaN values in label column
    train_df['label'] = train_df['label'].fillna('None')
    valid_df['label'] = valid_df['label'].fillna('None')
    test_df['label'] = test_df['label'].fillna('None')
    
    # Print class distribution
    print("Train label distribution:")
    print(train_df['label'].value_counts())
    print("\nTrain marker_category distribution:")
    print(train_df['marker_category'].value_counts())
    
    return train_df, valid_df, test_df

# Tokenization and embedding
class BengaliTokenizer:
    def __init__(self, max_vocab=50000, max_len=100):
        self.max_vocab = max_vocab
        self.max_len = max_len
        self.tokenizer = None
        self.word_index = None
        
    def fit_tokenizer(self, texts):
        self.tokenizer = tf.keras.preprocessing.text.Tokenizer(
            num_words=self.max_vocab,
            oov_token='<OOV>',
            filters=''
        )
        self.tokenizer.fit_on_texts(texts)
        self.word_index = self.tokenizer.word_index
        return self
    
    def transform(self, texts):
        if self.tokenizer is None:
            raise ValueError("Tokenizer not fitted yet")
        sequences = self.tokenizer.texts_to_sequences(texts)
        return tf.keras.preprocessing.sequence.pad_sequences(
            sequences, maxlen=self.max_len, padding='post', truncating='post'
        )

# Model architectures
def build_cnn_model(input_shape, num_classes, vocab_size, embedding_dim=100):
    model = keras.Sequential([
        layers.Embedding(vocab_size, embedding_dim, input_length=input_shape[0]),
        layers.Conv1D(64, 3, activation='relu', padding='same'),
        layers.MaxPooling1D(2),
        layers.Conv1D(128, 3, activation='relu', padding='same'),
        layers.GlobalMaxPooling1D(),
        layers.Dropout(0.3),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation='sigmoid')
    ])
    return model

def build_bilstm_model(input_shape, num_classes, vocab_size, embedding_dim=100):
    model = keras.Sequential([
        layers.Embedding(vocab_size, embedding_dim, input_length=input_shape[0]),
        layers.Bidirectional(layers.LSTM(128, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)),
        layers.Bidirectional(layers.LSTM(64, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)),
        layers.Bidirectional(layers.LSTM(32, dropout=0.2, recurrent_dropout=0.2)),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation='sigmoid')
    ])
    return model

def build_gru_model(input_shape, num_classes, vocab_size, embedding_dim=100):
    model = keras.Sequential([
        layers.Embedding(vocab_size, embedding_dim, input_length=input_shape[0]),
        layers.GRU(128, return_sequences=True, dropout=0.2, recurrent_dropout=0.2),
        layers.GRU(64, return_sequences=True, dropout=0.2, recurrent_dropout=0.2),
        layers.GRU(32, dropout=0.2, recurrent_dropout=0.2),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation='sigmoid')
    ])
    return model

def build_bigru_model(input_shape, num_classes, vocab_size, embedding_dim=100):
    model = keras.Sequential([
        layers.Embedding(vocab_size, embedding_dim, input_length=input_shape[0]),
        layers.Bidirectional(layers.GRU(128, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)),
        layers.Bidirectional(layers.GRU(64, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)),
        layers.Bidirectional(layers.GRU(32, dropout=0.2, recurrent_dropout=0.2)),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation='sigmoid')
    ])
    return model

def build_bilstm_cnn_model(input_shape, num_classes, vocab_size, embedding_dim=100):
    model = keras.Sequential([
        layers.Embedding(vocab_size, embedding_dim, input_length=input_shape[0]),
        layers.Bidirectional(layers.LSTM(128, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)),
        layers.Conv1D(64, 3, activation='relu', padding='same'),
        layers.MaxPooling1D(2),
        layers.Conv1D(128, 3, activation='relu', padding='same'),
        layers.GlobalMaxPooling1D(),
        layers.Dropout(0.3),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation='sigmoid')
    ])
    return model

def build_cnn_bigru_model(input_shape, num_classes, vocab_size, embedding_dim=100):
    model = keras.Sequential([
        layers.Embedding(vocab_size, embedding_dim, input_length=input_shape[0]),
        layers.Conv1D(64, 3, activation='relu', padding='same'),
        layers.MaxPooling1D(2),
        layers.Conv1D(128, 3, activation='relu', padding='same'),
        layers.Bidirectional(layers.GRU(128, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)),
        layers.Bidirectional(layers.GRU(64, dropout=0.2, recurrent_dropout=0.2)),
        layers.Dropout(0.3),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation='sigmoid')
    ])
    return model

def build_bilstm_bigru_model(input_shape, num_classes, vocab_size, embedding_dim=100):
    model = keras.Sequential([
        layers.Embedding(vocab_size, embedding_dim, input_length=input_shape[0]),
        layers.Bidirectional(layers.LSTM(128, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)),
        layers.Bidirectional(layers.GRU(128, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)),
        layers.Bidirectional(layers.LSTM(64, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)),
        layers.Bidirectional(layers.GRU(64, dropout=0.2, recurrent_dropout=0.2)),
        layers.Dropout(0.3),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation='sigmoid')
    ])
    return model

# Model training function
def train_model(model, X_train, y_train, X_val, y_val, model_name, num_classes, epochs=41, batch_size=32):
    """Train a model with early stopping and learning rate reduction"""
    
    # Callbacks
    early_stopping = callbacks.EarlyStopping(
        monitor='val_loss',
        patience=9,
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=0.00001,
        verbose=1
    )
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', 'precision', 'recall']
    )
    
    # Train model
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stopping, reduce_lr],
        verbose=1
    )
    
    return model, history

# Hyperparameter tuning
def tune_hyperparameters(X_train, y_train, X_val, y_val, model_builder, model_name, param_grid, num_classes):
    """Tune hyperparameters for a given model"""
    best_score = 0
    best_model = None
    best_params = None
    
    for params in ParameterGrid(param_grid):
        print(f"\nTuning {model_name} with params: {params}")
        
        model = model_builder(
            input_shape=X_train.shape[1:],
            num_classes=num_classes,
            vocab_size=50000,
            embedding_dim=params.get('embedding_dim', 100)
        )
        
        # Early stopping
        early_stopping = callbacks.EarlyStopping(
            monitor='val_loss',
            patience=9,
            restore_best_weights=True,
            verbose=0
        )
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=params.get('learning_rate', 0.001)),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=41,
            batch_size=params.get('batch_size', 32),
            callbacks=[early_stopping],
            verbose=0
        )
        
        val_accuracy = max(history.history['val_accuracy'])
        
        if val_accuracy > best_score:
            best_score = val_accuracy
            best_model = model
            best_params = params
            
        print(f"Validation accuracy: {val_accuracy:.4f}")
    
    print(f"\nBest parameters for {model_name}: {best_params}")
    print(f"Best validation accuracy: {best_score:.4f}")
    
    return best_model, best_params

# Function to handle multi-label classification
def train_multi_label_models(X_train, y_train_label, X_val, y_val_label, 
                            X_test, y_test_label, tokenizer, 
                            label_encoder_label, num_classes_label,
                            stopwords):
    
    # Multi-label binarization
    mlb = MultiLabelBinarizer(classes=sorted(label_encoder_label.classes_))
    y_train_label_bin = mlb.fit_transform(y_train_label)
    y_val_label_bin = mlb.transform(y_val_label)
    y_test_label_bin = mlb.transform(y_test_label)
    
    models_config = {
        'CNN': build_cnn_model,
        'BiLSTM': build_bilstm_model,
        'GRU': build_gru_model,
        'BiGRU': build_bigru_model,
        'BiLSTM_CNN': build_bilstm_cnn_model,
        'CNN_BiGRU': build_cnn_bigru_model,
        'BiLSTM_BiGRU': build_bilstm_bigru_model
    }
    
    predictions = {}
    histories = {}
    best_models = {}
    
    # Hyperparameter grids
    param_grids = {
        'CNN': {
            'embedding_dim': [100, 200],
            'learning_rate': [0.001, 0.0005],
            'batch_size': [32, 64]
        },
        'BiLSTM': {
            'embedding_dim': [100, 200],
            'learning_rate': [0.001, 0.0005],
            'batch_size': [32, 64]
        },
        'GRU': {
            'embedding_dim': [100, 200],
            'learning_rate': [0.001, 0.0005],
            'batch_size': [32, 64]
        },
        'BiGRU': {
            'embedding_dim': [100, 200],
            'learning_rate': [0.001, 0.0005],
            'batch_size': [32, 64]
        },
        'BiLSTM_CNN': {
            'embedding_dim': [100, 200],
            'learning_rate': [0.001, 0.0005],
            'batch_size': [32, 64]
        },
        'CNN_BiGRU': {
            'embedding_dim': [100, 200],
            'learning_rate': [0.001, 0.0005],
            'batch_size': [32, 64]
        },
        'BiLSTM_BiGRU': {
            'embedding_dim': [100, 200],
            'learning_rate': [0.001, 0.0005],
            'batch_size': [32, 64]
        }
    }
    
    for model_name, model_builder in models_config.items():
        print(f"\n{'='*50}")
        print(f"Training {model_name} model")
        print(f"{'='*50}")
        
        # Build model with default parameters
        model = model_builder(
            input_shape=X_train.shape[1:],
            num_classes=num_classes_label,
            vocab_size=50000,
            embedding_dim=100
        )
        
        # Train model
        model, history = train_model(
            model, X_train, y_train_label_bin, 
            X_val, y_val_label_bin,
            model_name, num_classes_label,
            epochs=37, batch_size=32
        )
        
        best_models[model_name] = model
        histories[model_name] = history
        
        # Make predictions
        y_pred_proba = model.predict(X_test)
        y_pred_bin = (y_pred_proba > 0.5).astype(int)
        
        # Convert back to labels
        y_pred_label = mlb.inverse_transform(y_pred_bin)
        
        predictions[model_name] = {
            'pred_proba': y_pred_proba,
            'pred_bin': y_pred_bin,
            'pred_label': y_pred_label,
            'true_label': y_test_label
        }
        
        # Calculate metrics
        print(f"\n{model_name} Performance:")
        print("-" * 40)
        print("Accuracy: {:.4f}".format(accuracy_score(y_test_label_bin, y_pred_bin)))
        print("F1 Score (micro): {:.4f}".format(f1_score(y_test_label_bin, y_pred_bin, average='micro')))
        print("F1 Score (macro): {:.4f}".format(f1_score(y_test_label_bin, y_pred_bin, average='macro')))
        
        # Classification report
        print("\nClassification Report:")
        target_names = list(mlb.classes_)
        print(classification_report(y_test_label_bin, y_pred_bin, 
                                 target_names=target_names, zero_division=0))
        
        # Confusion matrix for each class
        for i, class_name in enumerate(target_names):
            print(f"\nConfusion Matrix for {class_name}:")
            cm = confusion_matrix(y_test_label_bin[:, i], y_pred_bin[:, i])
            print(cm)
            
            # Plot confusion matrix
            plt.figure(figsize=(6, 5))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=['Negative', 'Positive'],
                       yticklabels=['Negative', 'Positive'])
            plt.title(f'Confusion Matrix - {model_name}\n{class_name}')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            plt.tight_layout()
            plt.savefig(f'{model_name}_confusion_matrix_{class_name}.png', dpi=300)
            plt.close()
    
    return best_models, predictions, histories, mlb

# Main execution
def main():
    # Set file paths
    train_path = '/kaggle/input/datasets/cn-marker-extraction-data/markers_train.csv'
    valid_path = '/kaggle/input/datasets/cn-marker-extraction-data/markers_val.csv'
    test_path = '/kaggle/input/datasets/cn-marker-extraction-data/markers_test.csv'
    stopwords_path = '/kaggle/input/datasets/cn-marker-extraction-data/stopwords-bn.txt'
    
    # Load data
    print("Loading datasets...")
    train_df, valid_df, test_df = load_data(train_path, valid_path, test_path)
    
    # Load stopwords
    stopwords = load_bengali_stopwords(stopwords_path)
    print(f"Loaded {len(stopwords)} Bengali stopwords")
    
    # Preprocess texts
    print("\nPreprocessing texts...")
    train_df['processed_text'] = train_df['text'].apply(lambda x: preprocess_text(x, stopwords))
    valid_df['processed_text'] = valid_df['text'].apply(lambda x: preprocess_text(x, stopwords))
    test_df['processed_text'] = test_df['text'].apply(lambda x: preprocess_text(x, stopwords))
    
    # Tokenizer
    print("\nInitializing tokenizer...")
    tokenizer = BengaliTokenizer(max_vocab=50000, max_len=100)
    all_texts = pd.concat([train_df['processed_text'], valid_df['processed_text'], test_df['processed_text']])
    tokenizer.fit_tokenizer(all_texts)
    
    # Transform texts
    X_train = tokenizer.transform(train_df['processed_text'])
    X_val = tokenizer.transform(valid_df['processed_text'])
    X_test = tokenizer.transform(test_df['processed_text'])
    
    # Encode labels
    label_encoder_label = LabelEncoder()
    all_labels_label = pd.concat([train_df['label'], valid_df['label'], test_df['label']])
    label_encoder_label.fit(all_labels_label)
    
    # Prepare labels as list of lists for multi-label
    y_train_label = train_df['label'].apply(lambda x: [x]).tolist()
    y_val_label = valid_df['label'].apply(lambda x: [x]).tolist()
    y_test_label = test_df['label'].apply(lambda x: [x]).tolist()
    
    num_classes_label = len(label_encoder_label.classes_)
    print(f"\nNumber of label classes: {num_classes_label}")
    print(f"Label classes: {label_encoder_label.classes_}")
    
    # Train models for label classification
    print("\n" + "="*60)
    print("TRAINING MODELS FOR LABEL CLASSIFICATION")
    print("="*60)
    
    label_models, label_predictions, label_histories, mlb_label = train_multi_label_models(
        X_train, y_train_label, 
        X_val, y_val_label,
        X_test, y_test_label,
        tokenizer, label_encoder_label,
        num_classes_label, stopwords
    )
    
    # Similarly train for marker_category
    print("\n" + "="*60)
    print("TRAINING MODELS FOR MARKER_CATEGORY CLASSIFICATION")
    print("="*60)
    
    # Prepare data for marker_category
    marker_encoder = LabelEncoder()
    all_markers = pd.concat([train_df['marker_category'], valid_df['marker_category'], test_df['marker_category']])
    marker_encoder.fit(all_markers)
    
    y_train_marker = train_df['marker_category'].apply(lambda x: [x]).tolist()
    y_val_marker = valid_df['marker_category'].apply(lambda x: [x]).tolist()
    y_test_marker = test_df['marker_category'].apply(lambda x: [x]).tolist()
    
    num_classes_marker = len(marker_encoder.classes_)
    print(f"\nNumber of marker categories: {num_classes_marker}")
    print(f"Marker categories: {marker_encoder.classes_}")
    
    marker_models, marker_predictions, marker_histories, mlb_marker = train_multi_label_models(
        X_train, y_train_marker,
        X_val, y_val_marker,
        X_test, y_test_marker,
        tokenizer, marker_encoder,
        num_classes_marker, stopwords
    )
    
    # Save predictions for all models
    print("\n" + "="*60)
    print("SAVING PREDICTIONS")
    print("="*60)
    
    # Create predictions directory
    os.makedirs('predictions', exist_ok=True)
    
    # Save label predictions
    for model_name, pred_dict in label_predictions.items():
        pred_labels = pred_dict['pred_label']
        pred_proba = pred_dict['pred_proba']
        
        # Create dataframe with predictions
        pred_df = test_df[['id', 'text']].copy()
        
        # Add predictions
        pred_df['label_predicted'] = [labels[0] if labels else 'None' for labels in pred_labels]
        
        # Add probability scores for each class
        for i, class_name in enumerate(mlb_label.classes_):
            pred_df[f'prob_{class_name}'] = pred_proba[:, i]
        
        # Add actual labels if available
        if 'label' in test_df.columns:
            pred_df['actual_label'] = test_df['label']
        
        # Save to CSV
        csv_path = f'predictions/label_{model_name}_predictions.csv'
        pred_df.to_csv(csv_path, index=False)
        print(f"Saved: {csv_path}")
    
    # Save marker_category predictions
    for model_name, pred_dict in marker_predictions.items():
        pred_labels = pred_dict['pred_label']
        pred_proba = pred_dict['pred_proba']
        
        # Create dataframe with predictions
        pred_df = test_df[['id', 'text']].copy()
        
        # Add predictions
        pred_df['marker_category_predicted'] = [labels[0] if labels else 'NONE' for labels in pred_labels]
        
        # Add probability scores for each class
        for i, class_name in enumerate(mlb_marker.classes_):
            pred_df[f'prob_{class_name}'] = pred_proba[:, i]
        
        # Add actual marker categories if available
        if 'marker_category' in test_df.columns:
            pred_df['actual_marker_category'] = test_df['marker_category']
        
        # Save to CSV
        csv_path = f'predictions/marker_{model_name}_predictions.csv'
        pred_df.to_csv(csv_path, index=False)
        print(f"Saved: {csv_path}")
    
    # Create zip file
    print("\nCreating zip file...")
    with zipfile.ZipFile('predictions.zip', 'w') as zipf:
        for file in os.listdir('predictions'):
            zipf.write(f'predictions/{file}', file)
    print("Created: predictions.zip")
    
    # Save models and tokenizer
    print("\nSaving models and tokenizer...")
    for model_name, model in label_models.items():
        model.save(f'label_{model_name}_model.h5')
        
    for model_name, model in marker_models.items():
        model.save(f'marker_{model_name}_model.h5')
    
    # Save tokenizer and encoders
    with open('tokenizer.pickle', 'wb') as handle:
        pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
    with open('label_encoder.pickle', 'wb') as handle:
        pickle.dump(label_encoder_label, handle, protocol=pickle.HIGHEST_PROTOCOL)
    with open('marker_encoder.pickle', 'wb') as handle:
        pickle.dump(marker_encoder, handle, protocol=pickle.HIGHEST_PROTOCOL)
    with open('mlb_label.pickle', 'wb') as handle:
        pickle.dump(mlb_label, handle, protocol=pickle.HIGHEST_PROTOCOL)
    with open('mlb_marker.pickle', 'wb') as handle:
        pickle.dump(mlb_marker, handle, protocol=pickle.HIGHEST_PROTOCOL)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print("\nAll models trained and predictions saved successfully!")
    print("Check the 'predictions' folder for CSV files and 'predictions.zip'")
    
    # Plot training history
    print("\nPlotting training histories...")
    for model_name, history in label_histories.items():
        plot_training_history(history, model_name, 'label')
    
    for model_name, history in marker_histories.items():
        plot_training_history(history, model_name, 'marker')

def plot_training_history(history, model_name, task_type):
    """Plot training and validation metrics"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot accuracy
    axes[0].plot(history.history['accuracy'], label='Training Accuracy')
    axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy')
    axes[0].set_title(f'{model_name} - Accuracy ({task_type})')
    axes[0].set_xlabel('Epochs')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)
    
    # Plot loss
    axes[1].plot(history.history['loss'], label='Training Loss')
    axes[1].plot(history.history['val_loss'], label='Validation Loss')
    axes[1].set_title(f'{model_name} - Loss ({task_type})')
    axes[1].set_xlabel('Epochs')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(f'{task_type}_{model_name}_training_history.png', dpi=300)
    plt.close()

if __name__ == "__main__":
    main()