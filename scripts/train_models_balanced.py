import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.utils import resample
import joblib
import json
import datetime
import matplotlib.pyplot as plt
import seaborn as sns

def check_class_balance(df):
    """Check and visualize class distribution"""
    print("\n" + "="*60)
    print("CLASS DISTRIBUTION ANALYSIS")
    print("="*60)
    
    class_counts = df['label'].value_counts()
    total = len(df)
    
    print(f"\nTotal samples: {total}")
    print(f"\nClass breakdown:")
    print(f"  Fake (0): {class_counts.get(0, 0)} samples ({class_counts.get(0, 0)/total*100:.2f}%)")
    print(f"  Real (1): {class_counts.get(1, 0)} samples ({class_counts.get(1, 0)/total*100:.2f}%)")
    
    # Calculate imbalance ratio
    if len(class_counts) == 2:
        imbalance_ratio = max(class_counts) / min(class_counts)
        print(f"\nImbalance ratio: {imbalance_ratio:.2f}:1")
        
        if imbalance_ratio > 1.5:
            print("Dataset is IMBALANCED - Balancing recommended")
            return True, class_counts
        else:
            print("Dataset is reasonably BALANCED")
            return False, class_counts
    
    return False, class_counts

def balance_dataset(df, method='downsample'):
    """Balance the dataset using downsampling or upsampling"""
    print(f"\n{'='*60}")
    print(f"BALANCING DATASET - Method: {method.upper()}")
    print("="*60)
    
    fake_news = df[df['label'] == 0]
    real_news = df[df['label'] == 1]
    
    print(f"\nBefore balancing:")
    print(f"  Fake news: {len(fake_news)}")
    print(f"  Real news: {len(real_news)}")
    
    if method == 'downsample':
        target_size = min(len(fake_news), len(real_news))
        
        if len(fake_news) > len(real_news):
            fake_news = resample(fake_news, 
                               replace=False,
                               n_samples=target_size,
                               random_state=42)
        else:
            real_news = resample(real_news,
                               replace=False,
                               n_samples=target_size,
                               random_state=42)
    
    elif method == 'upsample':
        target_size = max(len(fake_news), len(real_news))
        
        if len(fake_news) < len(real_news):
            fake_news = resample(fake_news,
                               replace=True,
                               n_samples=target_size,
                               random_state=42)
        else:
            real_news = resample(real_news,
                               replace=True,
                               n_samples=target_size,
                               random_state=42)
    
    elif method == 'hybrid':
        target_size = int((len(fake_news) + len(real_news)) / 2)
        
        fake_news = resample(fake_news,
                           replace=(len(fake_news) < target_size),
                           n_samples=target_size,
                           random_state=42)
        
        real_news = resample(real_news,
                           replace=(len(real_news) < target_size),
                           n_samples=target_size,
                           random_state=42)
    
    df_balanced = pd.concat([fake_news, real_news])
    df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"\nAfter balancing:")
    print(f"  Fake news: {len(df_balanced[df_balanced['label'] == 0])}")
    print(f"  Real news: {len(df_balanced[df_balanced['label'] == 1])}")
    print(f"  Total: {len(df_balanced)}")
    print("Dataset balanced successfully!")
    
    return df_balanced

def plot_class_distribution(before_counts, after_counts, save_path='models/class_distribution.png'):
    """Plot before and after class distribution"""
    import os
    os.makedirs('models', exist_ok=True)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    labels = ['Fake', 'Real']
    before_values = [before_counts.get(0, 0), before_counts.get(1, 0)]
    ax1.bar(labels, before_values, color=['#ef4444', '#10b981'])
    ax1.set_title('Before Balancing', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Number of Samples')
    for i, v in enumerate(before_values):
        ax1.text(i, v + max(before_values)*0.02, str(v), ha='center', fontweight='bold')
    
    after_values = [after_counts.get(0, 0), after_counts.get(1, 0)]
    ax2.bar(labels, after_values, color=['#ef4444', '#10b981'])
    ax2.set_title('After Balancing', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Number of Samples')
    for i, v in enumerate(after_values):
        ax2.text(i, v + max(after_values)*0.02, str(v), ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nClass distribution plot saved to: {save_path}")
    plt.close()

def train_models(balance_method='downsample', auto_balance=True):
    """Train all models with improved regularization to prevent overfitting"""
    
    print("\n" + "="*60)
    print("FAKE NEWS DETECTION - MODEL TRAINING")
    print("With Regularization to Prevent Overfitting")
    print("="*60)
    print(f"Started at: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Load preprocessed data
    print("\nLoading preprocessed data...")
    df = pd.read_csv('data/preprocessed_data.csv')
    
    print(f"Loaded {len(df)} samples")
    
    # Check for duplicates
    print("\nChecking for duplicate articles...")
    duplicates = df.duplicated(subset=['cleaned_content']).sum()
    if duplicates > 0:
        print(f"Found {duplicates} duplicate articles - removing...")
        df = df.drop_duplicates(subset=['cleaned_content'])
        print(f"Removed duplicates. New total: {len(df)}")
    else:
        print("No duplicates found")
    
    # Check class balance
    needs_balancing, before_counts = check_class_balance(df)
    
    # Balance if needed
    if needs_balancing and auto_balance:
        df_balanced = balance_dataset(df, method=balance_method)
        after_counts = df_balanced['label'].value_counts()
        plot_class_distribution(before_counts, after_counts)
        df = df_balanced
    else:
        after_counts = before_counts
        if not auto_balance:
            print("\nAuto-balancing is disabled")
    
    # Prepare features and labels
    X = df['cleaned_content']
    y = df['label']
    
    # Split data with stratification: 60% train, 20% validation, 20% test
    print("\nSplitting data (60% train, 20% validation, 20% test)...")
    
    # First split: 60% train, 40% temp (validation + test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=42, stratify=y
    )
    
    # Second split: Split temp into 50% validation, 50% test (20% each of total)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    
    print(f"  Training samples: {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)")
    print(f"  Validation samples: {len(X_val)} ({len(X_val)/len(X)*100:.1f}%)")
    print(f"  Testing samples: {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)")
    print(f"\n  Train distribution: Fake={sum(y_train==0)}, Real={sum(y_train==1)}")
    print(f"  Validation distribution: Fake={sum(y_val==0)}, Real={sum(y_val==1)}")
    print(f"  Test distribution: Fake={sum(y_test==0)}, Real={sum(y_test==1)}")
    
    # TF-IDF Vectorization with BETTER regularization
    print("\nVectorizing text with TF-IDF (with regularization)...")
    vectorizer = TfidfVectorizer(
        max_features=3000,      # Reduced from 5000 to prevent overfitting
        ngram_range=(1, 2),     # Unigrams and bigrams
        min_df=5,               # Increased from 2 - ignore very rare words
        max_df=0.7,             # Reduced from 0.9 - ignore very common words
        sublinear_tf=True       # Apply sublinear scaling
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    print(f"Feature vector shape: {X_train_vec.shape}")
    print(f"Features reduced from {len(vectorizer.vocabulary_)} to {X_train_vec.shape[1]}")
    
    # Save vectorizer
    import os
    os.makedirs('models', exist_ok=True)
    joblib.dump(vectorizer, 'models/tfidf_vectorizer.pkl')
    print("Vectorizer saved")
    
    print("\n" + "="*60)
    print("TRAINING MODELS WITH REGULARIZATION")
    print("="*60)
    
    models = {}
    results = {}
    
    # 1. Logistic Regression with stronger regularization
    print("\n[1/4] Training Logistic Regression...")
    lr_model = LogisticRegression(
        max_iter=1000,
        random_state=42,
        class_weight='balanced',
        solver='liblinear',
        C=0.5,                  # Stronger regularization (lower C = more regularization)
        penalty='l2'            # L2 regularization
    )
    lr_model.fit(X_train_vec, y_train)
    lr_pred = lr_model.predict(X_test_vec)
    lr_accuracy = accuracy_score(y_test, lr_pred)
    lr_f1 = f1_score(y_test, lr_pred, average='weighted')
    
    print(f"Accuracy: {lr_accuracy:.4f}")
    print(f"F1-Score: {lr_f1:.4f}")
    models['logistic_regression'] = lr_model
    results['logistic_regression'] = {
        'accuracy': lr_accuracy,
        'f1_score': lr_f1
    }
    
    # 2. Random Forest with constraints to prevent overfitting
    print("\n[2/4] Training Random Forest...")
    rf_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        class_weight='balanced',
        max_depth=20,           # Reduced from 50 to prevent overfitting
        min_samples_split=20,   # Require more samples to split
        min_samples_leaf=10,    # Require more samples per leaf
        max_features='sqrt'     # Use sqrt of features instead of all
    )
    rf_model.fit(X_train_vec, y_train)
    rf_pred = rf_model.predict(X_test_vec)
    rf_accuracy = accuracy_score(y_test, rf_pred)
    rf_f1 = f1_score(y_test, rf_pred, average='weighted')
    
    print(f"Accuracy: {rf_accuracy:.4f}")
    print(f"F1-Score: {rf_f1:.4f}")
    models['random_forest'] = rf_model
    results['random_forest'] = {
        'accuracy': rf_accuracy,
        'f1_score': rf_f1
    }
    
    # 3. SVM with regularization
    print("\n[3/4] Training SVM...")
    svm_model = SVC(
        kernel='linear',
        probability=True,
        random_state=42,
        class_weight='balanced',
        C=0.5                   # Stronger regularization
    )
    svm_model.fit(X_train_vec, y_train)
    svm_pred = svm_model.predict(X_test_vec)
    svm_accuracy = accuracy_score(y_test, svm_pred)
    svm_f1 = f1_score(y_test, svm_pred, average='weighted')
    
    print(f"Accuracy: {svm_accuracy:.4f}")
    print(f"F1-Score: {svm_f1:.4f}")
    models['svm'] = svm_model
    results['svm'] = {
        'accuracy': svm_accuracy,
        'f1_score': svm_f1
    }
    
    # 4. Ensemble Model
    print("\n[4/4] Training Ensemble Model (Voting Classifier)...")
    ensemble_model = VotingClassifier(
        estimators=[
            ('lr', lr_model),
            ('rf', rf_model),
            ('svm', svm_model)
        ],
        voting='soft',
        weights=[1, 1, 1]
    )
    ensemble_model.fit(X_train_vec, y_train)
    ensemble_pred = ensemble_model.predict(X_test_vec)
    ensemble_accuracy = accuracy_score(y_test, ensemble_pred)
    ensemble_f1 = f1_score(y_test, ensemble_pred, average='weighted')
    
    print(f"Accuracy: {ensemble_accuracy:.4f}")
    print(f"F1-Score: {ensemble_f1:.4f}")
    models['ensemble'] = ensemble_model
    results['ensemble'] = {
        'accuracy': ensemble_accuracy,
        'f1_score': ensemble_f1
    }
    
    # Save all models
    print("\nSaving models...")
    for name, model in models.items():
        joblib.dump(model, f'models/{name}.pkl')
        print(f"{name}.pkl saved")
    
    # Save feature names for explanation
    feature_names = vectorizer.get_feature_names_out().tolist()
    with open('models/feature_names.json', 'w') as f:
        json.dump(feature_names, f)
    print("feature_names.json saved")
    
    # Save results and metadata
    metadata = {
        'training_date': datetime.datetime.now().isoformat(),
        'total_samples': int(len(df)),  # Convert to Python int
        'train_samples': int(len(X_train)),
        'test_samples': int(len(X_test)),
        'balanced': needs_balancing and auto_balance,
        'balance_method': balance_method if (needs_balancing and auto_balance) else None,
        'duplicates_removed': int(duplicates),  # Convert to Python int
        'regularization_applied': True,
        'tfidf_params': {
            'max_features': 3000,
            'min_df': 5,
            'max_df': 0.7,
            'ngram_range': '(1, 2)'
        },
        'class_distribution': {
            'before': {
                'fake': int(before_counts.get(0, 0)),
                'real': int(before_counts.get(1, 0))
            },
            'after': {
                'fake': int(after_counts.get(0, 0)),
                'real': int(after_counts.get(1, 0))
            }
        },
        'results': {
            # Convert numpy floats to Python floats
            model_name: {
                'accuracy': float(metrics['accuracy']),
                'f1_score': float(metrics['f1_score'])
            }
            for model_name, metrics in results.items()
        },
        'model_version': 'v2.0_regularized'
    }
        
    with open('models/training_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=4)
    
    print("training_metadata.json saved")
    
    # Print final results
    print("\n" + "="*60)
    print("TRAINING COMPLETE - FINAL RESULTS")
    print("="*60)
    
    print("\n📊 Model Performance Summary:")
    print("-" * 60)
    print(f"{'Model':<25} {'Accuracy':<15} {'F1-Score':<15}")
    print("-" * 60)
    for model_name, metrics in results.items():
        print(f"{model_name.replace('_', ' ').title():<25} {metrics['accuracy']:<15.4f} {metrics['f1_score']:<15.4f}")
    print("-" * 60)
    
    # Realistic accuracy check
    if ensemble_accuracy > 0.97:
        print("\nWARNING: Accuracy above 97% may indicate overfitting!")
        print("Expected realistic range: 85-95%")
    elif ensemble_accuracy >= 0.85:
        print(f"\nGood accuracy range: {ensemble_accuracy:.1%}")
        print("This is realistic for fake news detection!")
    else:
        print(f"\nAccuracy below 85%: {ensemble_accuracy:.1%}")
        print("Consider adjusting parameters or collecting more data")
    
    # Best model
    best_model = max(results.items(), key=lambda x: x[1]['accuracy'])
    print(f"\nBest Model: {best_model[0].replace('_', ' ').title()}")
    print(f"   Accuracy: {best_model[1]['accuracy']:.4f}")
    print(f"   F1-Score: {best_model[1]['f1_score']:.4f}")
    
    # Detailed classification report
    print("\n" + "="*60)
    print("DETAILED CLASSIFICATION REPORT (ENSEMBLE MODEL)")
    print("="*60)
    print(classification_report(y_test, ensemble_pred, 
                                target_names=['Fake', 'Real'],
                                digits=4))
    
    # Confusion matrix
    print("Confusion Matrix (Ensemble Model):")
    cm = confusion_matrix(y_test, ensemble_pred)
    print(cm)
    print(f"\nTrue Negatives (Fake correctly identified): {cm[0][0]}")
    print(f"False Positives (Real incorrectly labeled as Fake): {cm[1][0]}")
    print(f"False Negatives (Fake incorrectly labeled as Real): {cm[0][1]}")
    print(f"True Positives (Real correctly identified): {cm[1][1]}")
    
    print(f"\nTraining completed at: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)
    
    return results, metadata

if __name__ == "__main__":
    import os
    import sys
    
    os.makedirs('models', exist_ok=True)
    
    if not os.path.exists('data/preprocessed_data.csv'):
        print("Error: preprocessed_data.csv not found!")
        print("Please run fetch_data.py and preprocess.py first.")
        sys.exit(1)
    
    print("\nStarting model training with regularization...")
    print("This will:")
    print("  1. Remove duplicate articles")
    print("  2. Check for class imbalance")
    print("  3. Apply regularization to prevent overfitting")
    print("  4. Train all models (LR, RF, SVM, Ensemble)")
    print("  5. Save models with feature names for explanations")
    
    results, metadata = train_models(
        balance_method='downsample',
        auto_balance=True
    )
    
    print("\nAll done! Your models are ready to use.")
    print("You can now start the Flask backend with: python backend/app.py")