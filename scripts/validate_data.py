# validate_data.py - Validate dataset setup and quality
import os
import json
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple

def check_kaggle_dataset() -> Tuple[bool, Dict]:
    """Check if Kaggle dataset is present"""
    print("\n" + "="*60)
    print("CHECKING KAGGLE DATASET")
    print("="*60)
    
    data_dir = Path('data')
    status = {
        'found': False,
        'files': [],
        'count': 0
    }
    
    # Check for Fake.csv
    fake_found = False
    for name in ['Fake.csv', 'fake.csv', 'FAKE.csv']:
        if (data_dir / name).exists():
            status['files'].append(name)
            fake_found = True
            print(f"✓ Found: {name}")
            break
    
    if not fake_found:
        print("✗ Missing: Fake.csv")
    
    # Check for True.csv
    true_found = False
    for name in ['True.csv', 'true.csv', 'TRUE.csv']:
        if (data_dir / name).exists():
            status['files'].append(name)
            true_found = True
            print(f"✓ Found: {name}")
            break
    
    if not true_found:
        print("✗ Missing: True.csv")
    
    status['found'] = fake_found and true_found
    
    if status['found']:
        try:
            fake_df = pd.read_csv(data_dir / status['files'][0])
            true_df = pd.read_csv(data_dir / status['files'][1])
            status['count'] = len(fake_df) + len(true_df)
            print(f"\n✓ Kaggle dataset ready: {status['count']:,} articles")
        except Exception as e:
            print(f"\n✗ Error reading files: {e}")
            status['found'] = False
    else:
        print("\n✗ Kaggle dataset incomplete")
        print("   Download from: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset")
    
    return status['found'], status

def check_fakenewsnet_dataset() -> Tuple[bool, Dict]:
    """Check if FakeNewsNet dataset is present"""
    print("\n" + "="*60)
    print("CHECKING FAKENEWSNET DATASET")
    print("="*60)
    
    data_dir = Path('data')
    status = {
        'found': False,
        'sources': {},
        'total_count': 0
    }
    
    # Define expected directories
    expected = {
        'gossipcop_fake': ['gossipcop_fake', 'gossipcop-fake', 'GossipCop_fake', 'GossipCop-Fake'],
        'gossipcop_real': ['gossipcop_real', 'gossipcop-real', 'GossipCop_real', 'GossipCop-Real'],
        'politifact_fake': ['politifact_fake', 'politifact-fake', 'PolitiFact_fake', 'PolitiFact-Fake'],
        'politifact_real': ['politifact_real', 'politifact-real', 'PolitiFact_real', 'PolitiFact-Real']
    }
    
    found_count = 0
    
    for source_type, possible_names in expected.items():
        found = False
        
        for name in possible_names:
            dir_path = data_dir / name
            
            if dir_path.exists() and dir_path.is_dir():
                # Count files
                json_files = list(dir_path.glob('*.json'))
                csv_files = list(dir_path.glob('*.csv'))
                total_files = len(json_files) + len(csv_files)
                
                if total_files > 0:
                    # Try to count actual articles in CSV files
                    csv_article_count = 0
                    for csv_file in csv_files:
                        try:
                            df = pd.read_csv(csv_file, nrows=0)  # Just read headers
                            csv_article_count += sum(1 for _ in open(csv_file)) - 1  # Count lines minus header
                        except:
                            pass
                    
                    status['sources'][source_type] = {
                        'directory': name,
                        'json_files': len(json_files),
                        'csv_files': len(csv_files),
                        'total_files': total_files,
                        'estimated_articles': csv_article_count if csv_article_count > 0 else total_files
                    }
                    status['total_count'] += total_files
                    found = True
                    found_count += 1
                    
                    print(f"✓ Found: {name}/")
                    print(f"    CSV files: {len(csv_files)}")
                    if csv_article_count > 0:
                        print(f"    Estimated articles: ~{csv_article_count:,}")
                    print(f"    JSON files: {len(json_files)}")
                    break
        
        if not found:
            print(f"✗ Missing: {source_type}/ (tried: {', '.join(possible_names)})")
    
    status['found'] = found_count > 0
    
    if status['found']:
        print(f"\n✓ FakeNewsNet dataset found: {found_count}/4 sources")
        print(f"  Total files: {status['total_count']:,}")
    else:
        print("\n✗ FakeNewsNet dataset not found")
        print("   Download from: https://github.com/KaiDMML/FakeNewsNet")
        print("   Or get CSV files from Kaggle FakeNewsNet datasets")
    
    return status['found'], status

def validate_combined_dataset() -> bool:
    """Validate the combined dataset"""
    print("\n" + "="*60)
    print("CHECKING COMBINED DATASET")
    print("="*60)
    
    file_path = 'data/fakenews_dataset.csv'
    
    if not os.path.exists(file_path):
        print("✗ Combined dataset not found: data/fakenews_dataset.csv")
        print("   Run: python fetch_data.py")
        return False
    
    try:
        df = pd.read_csv(file_path)
        
        print(f"✓ Combined dataset found")
        print(f"  Total articles: {len(df):,}")
        
        # Check required columns
        required_cols = ['title', 'text', 'label']
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            print(f"✗ Missing columns: {missing_cols}")
            return False
        
        print(f"  Required columns: ✓")
        
        # Check label distribution
        label_counts = df['label'].value_counts()
        print(f"\n  Label distribution:")
        print(f"    Fake (0): {label_counts.get(0, 0):,} ({label_counts.get(0, 0)/len(df)*100:.1f}%)")
        print(f"    Real (1): {label_counts.get(1, 0):,} ({label_counts.get(1, 0)/len(df)*100:.1f}%)")
        
        # Check for sources
        if 'source' in df.columns:
            print(f"\n  Data sources:")
            for source, count in df['source'].value_counts().items():
                print(f"    {source}: {count:,} ({count/len(df)*100:.1f}%)")
        
        # Check for empty content
        empty_title = df['title'].isna().sum()
        empty_text = df['text'].isna().sum()
        
        if empty_title > 0 or empty_text > 0:
            print(f"\n⚠ Warning: Found empty content")
            print(f"    Empty titles: {empty_title}")
            print(f"    Empty text: {empty_text}")
        
        print(f"\n✓ Combined dataset is valid")
        return True
        
    except Exception as e:
        print(f"✗ Error reading combined dataset: {e}")
        return False

def validate_preprocessed_dataset() -> bool:
    """Validate the preprocessed dataset"""
    print("\n" + "="*60)
    print("CHECKING PREPROCESSED DATASET")
    print("="*60)
    
    file_path = 'data/preprocessed_data.csv'
    
    if not os.path.exists(file_path):
        print("✗ Preprocessed dataset not found: data/preprocessed_data.csv")
        print("   Run: python preprocess.py")
        return False
    
    try:
        df = pd.read_csv(file_path)
        
        print(f"✓ Preprocessed dataset found")
        print(f"  Total articles: {len(df):,}")
        
        # Check required columns
        if 'cleaned_content' not in df.columns:
            print("✗ Missing 'cleaned_content' column")
            return False
        
        if 'label' not in df.columns:
            print("✗ Missing 'label' column")
            return False
        
        print(f"  Required columns: ✓")
        
        # Check content quality
        avg_length = df['cleaned_content'].str.len().mean()
        avg_words = df['cleaned_content'].str.split().str.len().mean()
        
        print(f"\n  Text statistics:")
        print(f"    Average length: {avg_length:.0f} characters")
        print(f"    Average words: {avg_words:.0f} words")
        
        # Check for suspiciously short content
        short_articles = (df['cleaned_content'].str.split().str.len() < 10).sum()
        if short_articles > 0:
            print(f"\n  ⚠ Warning: {short_articles} articles have < 10 words")
        
        # Check label distribution
        label_counts = df['label'].value_counts()
        print(f"\n  Label distribution:")
        print(f"    Fake (0): {label_counts.get(0, 0):,} ({label_counts.get(0, 0)/len(df)*100:.1f}%)")
        print(f"    Real (1): {label_counts.get(1, 0):,} ({label_counts.get(1, 0)/len(df)*100:.1f}%)")
        
        # Check balance
        imbalance_ratio = max(label_counts) / min(label_counts)
        if imbalance_ratio > 1.5:
            print(f"  ⚠ Dataset is imbalanced (ratio: {imbalance_ratio:.2f}:1)")
            print(f"     Consider running train_models_balanced.py with auto_balance=True")
        else:
            print(f"  ✓ Dataset is reasonably balanced")
        
        print(f"\n✓ Preprocessed dataset is valid")
        return True
        
    except Exception as e:
        print(f"✗ Error reading preprocessed dataset: {e}")
        return False

def check_trained_models() -> bool:
    """Check if models are trained"""
    print("\n" + "="*60)
    print("CHECKING TRAINED MODELS")
    print("="*60)
    
    models_dir = Path('models')
    
    if not models_dir.exists():
        print("✗ Models directory not found")
        print("   Run: python train_models_balanced.py")
        return False
    
    required_files = [
        'tfidf_vectorizer.pkl',
        'logistic_regression.pkl',
        'random_forest.pkl',
        'svm.pkl',
        'ensemble.pkl',
        'training_metadata.json'
    ]
    
    found_files = []
    missing_files = []
    
    for file in required_files:
        if (models_dir / file).exists():
            found_files.append(file)
            print(f"✓ Found: {file}")
        else:
            missing_files.append(file)
            print(f"✗ Missing: {file}")
    
    if missing_files:
        print(f"\n✗ Training incomplete: {len(missing_files)} files missing")
        print("   Run: python train_models_balanced.py")
        return False
    
    # Read and display metadata
    try:
        with open(models_dir / 'training_metadata.json', 'r') as f:
            metadata = json.load(f)
        
        print(f"\n✓ All models trained successfully")
        print(f"\n  Training Summary:")
        print(f"    Date: {metadata.get('training_date', 'Unknown')}")
        print(f"    Total samples: {metadata.get('total_samples', 'Unknown'):,}")
        print(f"    Train samples: {metadata.get('train_samples', 'Unknown'):,}")
        print(f"    Test samples: {metadata.get('test_samples', 'Unknown'):,}")
        
        if 'results' in metadata:
            print(f"\n  Model Performance:")
            for model, metrics in metadata['results'].items():
                acc = metrics.get('accuracy', 0)
                f1 = metrics.get('f1_score', 0)
                print(f"    {model}: Accuracy={acc:.4f}, F1={f1:.4f}")
                
                # Warning for suspiciously high accuracy
                if acc > 0.97:
                    print(f"      ⚠ Accuracy above 97% - possible overfitting")
        
        return True
        
    except Exception as e:
        print(f"\n⚠ Could not read metadata: {e}")
        return True  # Models exist even if metadata is unreadable

def generate_report() -> Dict:
    """Generate a comprehensive validation report"""
    print("\n" + "="*60)
    print("DATASET VALIDATION REPORT")
    print("="*60)
    
    report = {
        'kaggle': False,
        'fakenewsnet': False,
        'combined': False,
        'preprocessed': False,
        'models': False
    }
    
    # Check each component
    report['kaggle'], kaggle_status = check_kaggle_dataset()
    report['fakenewsnet'], fakenewsnet_status = check_fakenewsnet_dataset()
    report['combined'] = validate_combined_dataset()
    report['preprocessed'] = validate_preprocessed_dataset()
    report['models'] = check_trained_models()
    
    # Generate summary
    print("\n" + "="*60)
    print("VALIDATION SUMMARY")
    print("="*60)
    
    total_checks = len(report)
    passed_checks = sum(report.values())
    
    print(f"\nStatus: {passed_checks}/{total_checks} checks passed\n")
    
    print("Component Status:")
    print(f"  Kaggle Dataset:      {'✓' if report['kaggle'] else '✗'}")
    print(f"  FakeNewsNet Dataset: {'✓' if report['fakenewsnet'] else '✗'}")
    print(f"  Combined Dataset:    {'✓' if report['combined'] else '✗'}")
    print(f"  Preprocessed Data:   {'✓' if report['preprocessed'] else '✗'}")
    print(f"  Trained Models:      {'✓' if report['models'] else '✗'}")
    
    # Recommendations
    print("\n" + "="*60)
    print("RECOMMENDATIONS")
    print("="*60)
    
    if not report['kaggle'] and not report['fakenewsnet']:
        print("\n🔴 CRITICAL: No datasets found")
        print("   1. Download Kaggle dataset OR FakeNewsNet dataset")
        print("   2. See SETUP_FAKENEWSNET.md for instructions")
    
    elif not report['combined']:
        print("\n🟡 NEXT STEP: Combine datasets")
        print("   Run: python fetch_data.py")
    
    elif not report['preprocessed']:
        print("\n🟡 NEXT STEP: Preprocess data")
        print("   Run: python preprocess.py")
    
    elif not report['models']:
        print("\n🟡 NEXT STEP: Train models")
        print("   Run: python train_models_balanced.py")
    
    else:
        print("\n🟢 ALL SYSTEMS READY!")
        print("   Your fake news detector is fully set up")
        print("   Start the backend: python backend/app.py")
    
    # Data diversity recommendation
    if report['kaggle'] and not report['fakenewsnet']:
        print("\n💡 RECOMMENDATION: Add FakeNewsNet dataset")
        print("   - Improves model generalization")
        print("   - Reduces overfitting")
        print("   - Provides more diverse training data")
        print("   See SETUP_FAKENEWSNET.md for instructions")
    
    print("\n" + "="*60)
    
    return report

if __name__ == "__main__":
    print("\n" + "="*60)
    print("FAKE NEWS DETECTOR - DATA VALIDATION")
    print("="*60)
    print("This tool checks your dataset setup and provides recommendations\n")
    
    # Create data directory if it doesn't exist
    os.makedirs('data', exist_ok=True)
    
    # Run validation
    report = generate_report()
    
    # Exit with appropriate code
    if all(report.values()):
        exit(0)  # All good
    else:
        exit(1)  # Issues found