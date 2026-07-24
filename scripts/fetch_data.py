# fetch_data.py - Multi-Source Fake News Dataset Loader
import pandas as pd
import os
import json
from pathlib import Path
from typing import Optional, Dict, List

def load_kaggle_dataset() -> Optional[pd.DataFrame]:
    """
    Load the Kaggle Fake and Real News dataset
    Expected files: Fake.csv and True.csv in the data/ directory
    """
    print("\n" + "="*60)
    print("LOADING KAGGLE DATASET")
    print("="*60)
    
    data_dir = Path('data')
    fake_file_options = ['Fake.csv', 'fake.csv', 'FAKE.csv']
    true_file_options = ['True.csv', 'true.csv', 'TRUE.csv']
    
    fake_path = None
    true_path = None
    
    for filename in fake_file_options:
        path = data_dir / filename
        if path.exists():
            fake_path = path
            print(f"✓ Found fake news file: {filename}")
            break
    
    for filename in true_file_options:
        path = data_dir / filename
        if path.exists():
            true_path = path
            print(f"✓ Found real news file: {filename}")
            break
    
    if fake_path is None or true_path is None:
        print("✗ Kaggle dataset not found (Fake.csv and True.csv)")
        return None
    
    try:
        print("  Loading fake news articles...")
        fake_df = pd.read_csv(fake_path)
        fake_df['label'] = 0
        fake_df['source'] = 'kaggle'
        print(f"    ✓ Loaded {len(fake_df):,} fake news articles")
        
        print("  Loading real news articles...")
        true_df = pd.read_csv(true_path)
        true_df['label'] = 1
        true_df['source'] = 'kaggle'
        print(f"    ✓ Loaded {len(true_df):,} real news articles")
        
        combined_df = pd.concat([fake_df, true_df], ignore_index=True)
        print(f"  ✓ Total Kaggle articles: {len(combined_df):,}")
        
        return combined_df
        
    except Exception as e:
        print(f"✗ Error loading Kaggle dataset: {str(e)}")
        return None

def load_fakenewsnet_json_files(base_path: Path, dataset_type: str, label: int) -> Optional[pd.DataFrame]:
    """
    Load FakeNewsNet JSON files from a directory
    
    Parameters:
    -----------
    base_path : Path
        Base directory containing the JSON files
    dataset_type : str
        Dataset identifier (e.g., 'gossipcop_fake', 'politifact_real')
    label : int
        Label for the articles (0 = fake, 1 = real)
    """
    articles = []
    
    if not base_path.exists():
        return None
    
    json_files = list(base_path.glob('*.json'))
    
    if not json_files:
        return None
    
    print(f"  Found {len(json_files)} JSON files in {base_path.name}")
    
    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
                # Extract text from various possible fields
                title = data.get('title', '')
                text = data.get('text', data.get('content', data.get('article', '')))
                
                # Some FakeNewsNet files have nested structure
                if not text and 'data' in data:
                    text = data['data'].get('text', data['data'].get('content', ''))
                
                if title or text:
                    articles.append({
                        'title': title,
                        'text': text,
                        'label': label,
                        'source': dataset_type
                    })
        except Exception as e:
            continue
    
    if articles:
        df = pd.DataFrame(articles)
        print(f"    ✓ Loaded {len(df):,} articles from {dataset_type}")
        return df
    
    return None

def load_fakenewsnet_csv_files(base_path: Path, dataset_type: str, label: int) -> Optional[pd.DataFrame]:
    """
    Load FakeNewsNet CSV files from a directory
    Handles various CSV formats and column names
    """
    csv_files = list(base_path.glob('*.csv'))
    
    if not csv_files:
        return None
    
    print(f"  Found {len(csv_files)} CSV files in {base_path.name}")
    
    dfs = []
    total_articles = 0
    
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file, encoding='utf-8')
            
            # Handle different column name variations
            # Standardize 'title' column
            if 'title' not in df.columns:
                for col in ['Title', 'headline', 'Headline', 'news_title', 'article_title']:
                    if col in df.columns:
                        df = df.rename(columns={col: 'title'})
                        break
            
            # Standardize 'text' column
            if 'text' not in df.columns:
                for col in ['Text', 'content', 'Content', 'article', 'Article', 'body', 'Body', 'news_content']:
                    if col in df.columns:
                        df = df.rename(columns={col: 'text'})
                        break
            
            # Ensure we have either title or text
            if 'title' not in df.columns and 'text' not in df.columns:
                print(f"    ⚠ Skipping {csv_file.name}: No title or text column found")
                continue
            
            # Add missing columns
            if 'title' not in df.columns:
                df['title'] = ''
            if 'text' not in df.columns:
                df['text'] = ''
            
            # Add label and source
            df['label'] = label
            df['source'] = dataset_type
            
            # Keep only necessary columns
            df = df[['title', 'text', 'label', 'source']]
            
            # Remove rows with both title and text empty
            df = df[~((df['title'].isna() | (df['title'] == '')) & 
                     (df['text'].isna() | (df['text'] == '')))]
            
            if len(df) > 0:
                dfs.append(df)
                total_articles += len(df)
                print(f"    ✓ {csv_file.name}: {len(df):,} articles")
            
        except UnicodeDecodeError:
            # Try different encoding
            try:
                df = pd.read_csv(csv_file, encoding='latin-1')
                # ... rest of processing same as above
                if 'title' not in df.columns:
                    for col in ['Title', 'headline', 'Headline', 'news_title', 'article_title']:
                        if col in df.columns:
                            df = df.rename(columns={col: 'title'})
                            break
                
                if 'text' not in df.columns:
                    for col in ['Text', 'content', 'Content', 'article', 'Article', 'body', 'Body', 'news_content']:
                        if col in df.columns:
                            df = df.rename(columns={col: 'text'})
                            break
                
                if 'title' in df.columns or 'text' in df.columns:
                    if 'title' not in df.columns:
                        df['title'] = ''
                    if 'text' not in df.columns:
                        df['text'] = ''
                    
                    df['label'] = label
                    df['source'] = dataset_type
                    df = df[['title', 'text', 'label', 'source']]
                    df = df[~((df['title'].isna() | (df['title'] == '')) & 
                             (df['text'].isna() | (df['text'] == '')))]
                    
                    if len(df) > 0:
                        dfs.append(df)
                        total_articles += len(df)
                        print(f"    ✓ {csv_file.name}: {len(df):,} articles (latin-1 encoding)")
            except Exception as e:
                print(f"    ✗ Error reading {csv_file.name}: {str(e)}")
                continue
        except Exception as e:
            print(f"    ✗ Error reading {csv_file.name}: {str(e)}")
            continue
    
    if dfs:
        combined = pd.concat(dfs, ignore_index=True)
        print(f"    ✓ Loaded {len(combined):,} total articles from {dataset_type}")
        return combined
    
    return None

def load_fakenewsnet_dataset() -> Optional[pd.DataFrame]:
    """
    Load FakeNewsNet dataset (GossipCop and PolitiFact)
    Expected directory structure:
      data/
        gossipcop_fake/ or gossipcop-fake/
        gossipcop_real/ or gossipcop-real/
        politifact_fake/ or politifact-fake/
        politifact_real/ or politifact-real/
    """
    print("\n" + "="*60)
    print("LOADING FAKENEWSNET DATASET")
    print("="*60)
    
    data_dir = Path('data')
    datasets = []
    
    # Define dataset configurations with multiple possible directory names
    configs = [
        (['gossipcop_fake', 'gossipcop-fake', 'GossipCop_fake'], 'gossipcop_fake', 0),
        (['gossipcop_real', 'gossipcop-real', 'GossipCop_real'], 'gossipcop_real', 1),
        (['politifact_fake', 'politifact-fake', 'PolitiFact_fake'], 'politifact_fake', 0),
        (['politifact_real', 'politifact-real', 'PolitiFact_real'], 'politifact_real', 1),
    ]
    
    found_any = False
    
    for possible_names, dataset_type, label in configs:
        found = False
        
        for dir_name in possible_names:
            dataset_path = data_dir / dir_name
            
            if dataset_path.exists():
                found = True
                found_any = True
                print(f"\n✓ Found {dir_name} directory")
                
                # Try loading JSON files first
                df = load_fakenewsnet_json_files(dataset_path, dataset_type, label)
                
                # If no JSON files, try CSV files
                if df is None:
                    df = load_fakenewsnet_csv_files(dataset_path, dataset_type, label)
                
                if df is not None:
                    datasets.append(df)
                else:
                    print(f"    ✗ No valid JSON or CSV files found in {dir_name}")
                
                break
        
        if not found:
            print(f"✗ {dataset_type} not found (tried: {', '.join(possible_names)})")
    
    if not found_any:
        print("\n✗ FakeNewsNet dataset not found")
        print("\nExpected directory structure:")
        print("  data/gossipcop_fake/")
        print("  data/gossipcop_real/")
        print("  data/politifact_fake/")
        print("  data/politifact_real/")
        return None
    
    if not datasets:
        print("\n✗ No valid FakeNewsNet data could be loaded")
        return None
    
    combined_df = pd.concat(datasets, ignore_index=True)
    print(f"\n✓ Total FakeNewsNet articles: {len(combined_df):,}")
    
    return combined_df

def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize column names across different datasets
    """
    # Create mapping for common variations
    column_mapping = {}
    
    # Title variations
    if 'title' not in df.columns:
        for col in ['headline', 'Title', 'TITLE', 'news_title']:
            if col in df.columns:
                column_mapping[col] = 'title'
                break
    
    # Text variations
    if 'text' not in df.columns:
        for col in ['content', 'article', 'body', 'Text', 'TEXT', 'news_content', 'article_text']:
            if col in df.columns:
                column_mapping[col] = 'text'
                break
    
    if column_mapping:
        df = df.rename(columns=column_mapping)
    
    # Ensure required columns exist
    if 'title' not in df.columns and 'text' in df.columns:
        df['title'] = df['text'].str[:100]
    
    if 'text' not in df.columns and 'title' in df.columns:
        df['text'] = df['title']
    
    return df

def combine_all_datasets() -> Optional[pd.DataFrame]:
    """
    Load and combine all available datasets
    """
    print("\n" + "="*60)
    print("MULTI-SOURCE FAKE NEWS DATASET LOADER")
    print("="*60)
    
    os.makedirs('data', exist_ok=True)
    
    all_datasets = []
    dataset_stats = {}
    
    # Load Kaggle dataset
    kaggle_df = load_kaggle_dataset()
    if kaggle_df is not None:
        kaggle_df = standardize_columns(kaggle_df)
        all_datasets.append(kaggle_df)
        dataset_stats['kaggle'] = {
            'total': len(kaggle_df),
            'fake': sum(kaggle_df['label'] == 0),
            'real': sum(kaggle_df['label'] == 1)
        }
    
    # Load FakeNewsNet dataset
    fakenewsnet_df = load_fakenewsnet_dataset()
    if fakenewsnet_df is not None:
        fakenewsnet_df = standardize_columns(fakenewsnet_df)
        all_datasets.append(fakenewsnet_df)
        
        # Get stats by source type
        for source in fakenewsnet_df['source'].unique():
            source_df = fakenewsnet_df[fakenewsnet_df['source'] == source]
            dataset_stats[source] = {
                'total': len(source_df),
                'fake': sum(source_df['label'] == 0),
                'real': sum(source_df['label'] == 1)
            }
    
    if not all_datasets:
        print("\n" + "="*60)
        print("ERROR: NO DATASETS FOUND")
        print("="*60)
        print("\nPlease add at least one of the following:")
        print("\n1. KAGGLE DATASET:")
        print("   Download from: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset")
        print("   Place Fake.csv and True.csv in data/ directory")
        print("\n2. FAKENEWSNET DATASET:")
        print("   Download from: https://github.com/KaiDMML/FakeNewsNet")
        print("   Create directories: data/gossipcop_fake/, data/gossipcop_real/,")
        print("                       data/politifact_fake/, data/politifact_real/")
        print("   Place JSON or CSV files in respective directories")
        print("="*60)
        return None
    
    # Combine all datasets
    print("\n" + "="*60)
    print("COMBINING DATASETS")
    print("="*60)
    
    combined_df = pd.concat(all_datasets, ignore_index=True)
    
    # Remove duplicates based on content
    initial_len = len(combined_df)
    combined_df = combined_df.drop_duplicates(subset=['title', 'text'], keep='first')
    duplicates_removed = initial_len - len(combined_df)
    
    if duplicates_removed > 0:
        print(f"✓ Removed {duplicates_removed:,} duplicate articles")
    
    # Remove rows with missing text or title
    combined_df = combined_df.dropna(subset=['title', 'text'])
    combined_df = combined_df[combined_df['title'].str.len() > 0]
    combined_df = combined_df[combined_df['text'].str.len() > 0]
    
    # Shuffle the dataset
    combined_df = combined_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"✓ Total combined articles: {len(combined_df):,}")
    
    # Display comprehensive statistics
    print("\n" + "="*60)
    print("DATASET STATISTICS")
    print("="*60)
    
    print(f"\nOverall Statistics:")
    print(f"  Total articles: {len(combined_df):,}")
    print(f"  Fake news (0): {sum(combined_df['label'] == 0):,} ({sum(combined_df['label'] == 0)/len(combined_df)*100:.1f}%)")
    print(f"  Real news (1): {sum(combined_df['label'] == 1):,} ({sum(combined_df['label'] == 1)/len(combined_df)*100:.1f}%)")
    
    print(f"\nBreakdown by Source:")
    for source, stats in dataset_stats.items():
        print(f"\n  {source.upper()}:")
        print(f"    Total: {stats['total']:,}")
        print(f"    Fake: {stats['fake']:,}")
        print(f"    Real: {stats['real']:,}")
    
    # Show samples from different sources
    print("\n" + "="*60)
    print("SAMPLE DATA")
    print("="*60)
    
    for source in combined_df['source'].unique():
        source_df = combined_df[combined_df['source'] == source]
        if len(source_df) > 0:
            sample = source_df.iloc[0]
            print(f"\nSample from {source.upper()}:")
            print(f"  Label: {'FAKE' if sample['label'] == 0 else 'REAL'}")
            print(f"  Title: {str(sample['title'])[:100]}...")
            print(f"  Text: {str(sample['text'])[:100]}...")
    
    # Save combined dataset
    output_path = 'data/fakenews_dataset.csv'
    print(f"\n✓ Saving combined dataset to: {output_path}")
    combined_df.to_csv(output_path, index=False)
    
    # Save metadata
    metadata = {
        'total_articles': int(len(combined_df)),
        'fake_articles': int(sum(combined_df['label'] == 0)),
        'real_articles': int(sum(combined_df['label'] == 1)),
        'duplicates_removed': int(duplicates_removed),
        'sources': dataset_stats,
        'columns': list(combined_df.columns)
    }
    
    with open('data/dataset_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=4)
    
    print("\n" + "="*60)
    print("✓ DATASETS LOADED SUCCESSFULLY!")
    print("="*60)
    print(f"Saved to: {output_path}")
    print(f"Total articles: {len(combined_df):,}")
    print(f"Sources: {len(dataset_stats)}")
    print(f"Ready for preprocessing!")
    print("="*60)
    
    return combined_df

if __name__ == "__main__":
    print("\n" + "="*60)
    print("FAKE NEWS DATASET LOADER")
    print("Multi-Source Support: Kaggle + FakeNewsNet")
    print("="*60)
    
    # Check if dataset already processed
    if os.path.exists('data/fakenews_dataset.csv'):
        print("\n✓ Processed dataset already exists!")
        
        # Show existing stats
        try:
            df = pd.read_csv('data/fakenews_dataset.csv')
            print(f"  Total samples: {len(df):,}")
            print(f"  Fake: {sum(df['label'] == 0):,}")
            print(f"  Real: {sum(df['label'] == 1):,}")
            
            if 'source' in df.columns:
                print(f"  Sources: {', '.join(df['source'].unique())}")
        except:
            pass
        
        response = input("\nDo you want to reload from source files? (y/n): ").lower()
        
        if response != 'y':
            print("\nUsing existing dataset...")
            print("\n✓ You can now run: python preprocess.py")
            exit(0)
        else:
            print("\nReloading from source files...")
    
    # Load and combine all datasets
    df = combine_all_datasets()
    
    if df is not None:
        print("\n" + "="*60)
        print("NEXT STEPS")
        print("="*60)
        print("1. Run preprocessing: python preprocess.py")
        print("2. Train models: python train_models_balanced.py")
        print("3. Start backend: python backend/app.py")
        print("4. Start frontend: cd frontend && npm start")
        print("="*60)
    else:
        print("\n✗ Failed to load datasets")
        print("Please add datasets to the data/ directory")