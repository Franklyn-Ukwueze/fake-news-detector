# preprocess.py - Enhanced preprocessing for multi-source datasets
import pandas as pd
import re
import os
import json
from typing import Tuple

# Common English stopwords (manual list - no NLTK needed)
STOPWORDS = {
    'a', 'about', 'above', 'after', 'again', 'against', 'all', 'am', 'an', 'and',
    'any', 'are', 'as', 'at', 'be', 'because', 'been', 'before', 'being', 'below',
    'between', 'both', 'but', 'by', 'can', 'did', 'do', 'does', 'doing', 'down',
    'during', 'each', 'few', 'for', 'from', 'further', 'had', 'has', 'have',
    'having', 'he', 'her', 'here', 'hers', 'herself', 'him', 'himself', 'his',
    'how', 'i', 'if', 'in', 'into', 'is', 'it', 'its', 'itself', 'just', 'me',
    'might', 'more', 'most', 'must', 'my', 'myself', 'no', 'nor', 'not', 'now',
    'of', 'off', 'on', 'once', 'only', 'or', 'other', 'our', 'ours', 'ourselves',
    'out', 'over', 'own', 's', 'same', 'she', 'should', 'so', 'some', 'such',
    'than', 'that', 'the', 'their', 'theirs', 'them', 'themselves', 'then',
    'there', 'these', 'they', 'this', 'those', 'through', 'to', 'too', 'under',
    'until', 'up', 'very', 'was', 'we', 'were', 'what', 'when', 'where', 'which',
    'while', 'who', 'whom', 'why', 'will', 'with', 'you', 'your', 'yours',
    'yourself', 'yourselves'
}

def clean_text(text: str, remove_stopwords: bool = True) -> str:
    """
    Clean and preprocess text without NLTK dependencies
    
    Parameters:
    -----------
    text : str
        Input text to clean
    remove_stopwords : bool
        Whether to remove stopwords
    """
    if pd.isna(text) or text == '':
        return ""
    
    text = str(text)
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    
    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)
    
    # Remove special characters and digits (keep only letters and spaces)
    text = re.sub(r'[^a-z\s]', '', text)
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    # Remove stopwords if requested
    if remove_stopwords:
        words = text.split()
        text = ' '.join([word for word in words if word not in STOPWORDS and len(word) > 2])
    
    return text

def analyze_text_quality(df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """
    Analyze and filter text quality
    """
    print("\n" + "="*60)
    print("TEXT QUALITY ANALYSIS")
    print("="*60)
    
    stats = {}
    initial_count = len(df)
    
    # Calculate text lengths
    df['title_length'] = df['title'].astype(str).str.len()
    df['text_length'] = df['text'].astype(str).str.len()
    df['total_length'] = df['title_length'] + df['text_length']
    
    print(f"\nText Length Statistics:")
    print(f"  Average title length: {df['title_length'].mean():.0f} chars")
    print(f"  Average text length: {df['text_length'].mean():.0f} chars")
    print(f"  Median text length: {df['text_length'].median():.0f} chars")
    
    # Filter 1: Remove very short articles (likely incomplete)
    min_length = 100  # Minimum 100 characters total
    df = df[df['total_length'] >= min_length]
    removed_short = initial_count - len(df)
    
    if removed_short > 0:
        print(f"\n✓ Removed {removed_short:,} articles (too short: < {min_length} chars)")
    
    # Filter 2: Remove articles with suspicious patterns
    initial_suspicious = len(df)
    
    # Remove articles that are mostly numbers or special chars
    df['alpha_ratio'] = df['text'].apply(lambda x: sum(c.isalpha() or c.isspace() for c in str(x)) / max(len(str(x)), 1))
    df = df[df['alpha_ratio'] > 0.7]  # At least 70% letters
    
    removed_suspicious = initial_suspicious - len(df)
    if removed_suspicious > 0:
        print(f"✓ Removed {removed_suspicious:,} articles (low text quality)")
    
    # Drop temporary columns
    df = df.drop(['title_length', 'text_length', 'total_length', 'alpha_ratio'], axis=1)
    
    stats['initial_count'] = initial_count
    stats['after_filtering'] = len(df)
    stats['removed_short'] = removed_short
    stats['removed_suspicious'] = removed_suspicious
    
    print(f"\nTotal removed: {initial_count - len(df):,} articles")
    print(f"Remaining: {len(df):,} articles ({len(df)/initial_count*100:.1f}%)")
    
    return df, stats

def balance_sources(df: pd.DataFrame, target_balance: float = 0.3) -> pd.DataFrame:
    """
    Balance representation from different sources if one dominates
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    target_balance : float
        Maximum fraction any single source should represent
    """
    if 'source' not in df.columns:
        return df
    
    print("\n" + "="*60)
    print("SOURCE BALANCING")
    print("="*60)
    
    source_counts = df['source'].value_counts()
    total = len(df)
    
    print("\nSource distribution:")
    for source, count in source_counts.items():
        print(f"  {source}: {count:,} ({count/total*100:.1f}%)")
    
    # Check if any source is too dominant
    max_source = source_counts.max()
    if max_source / total > target_balance and len(source_counts) > 1:
        print(f"\n⚠ Source imbalance detected (max: {max_source/total*100:.1f}%)")
        print(f"Applying balanced sampling...")
        
        # Calculate target count per source
        target_per_source = int(total * target_balance)
        
        balanced_dfs = []
        for source in source_counts.index:
            source_df = df[df['source'] == source]
            
            if len(source_df) > target_per_source:
                # Downsample this source
                source_df = source_df.sample(n=target_per_source, random_state=42)
                print(f"  Downsampled {source}: {len(source_df):,} articles")
            else:
                print(f"  Kept all {source}: {len(source_df):,} articles")
            
            balanced_dfs.append(source_df)
        
        df = pd.concat(balanced_dfs, ignore_index=True)
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        print(f"\n✓ Balanced total: {len(df):,} articles")
    else:
        print("\n✓ Sources are reasonably balanced, no adjustment needed")
    
    return df

def preprocess_dataset(input_file: str = 'data/fakenews_dataset.csv', 
                      output_file: str = 'data/preprocessed_data.csv',
                      remove_stopwords: bool = True,
                      balance_sources_flag: bool = False) -> pd.DataFrame:
    """
    Load and preprocess the fake news dataset
    
    Parameters:
    -----------
    input_file : str
        Path to input CSV file
    output_file : str
        Path to save preprocessed CSV
    remove_stopwords : bool
        Whether to remove stopwords
    balance_sources_flag : bool
        Whether to balance different data sources
    """
    print("\n" + "="*60)
    print("FAKE NEWS DATA PREPROCESSING")
    print("Multi-Source Dataset Support")
    print("="*60)
    
    # Check if input file exists
    if not os.path.exists(input_file):
        print(f"\nERROR: Input file not found: {input_file}")
        print("Please run fetch_data.py first to download the dataset.")
        return None
    
    # Load dataset
    print(f"\nLoading dataset from: {input_file}")
    df = pd.read_csv(input_file)
    
    initial_count = len(df)
    print(f"✓ Loaded {initial_count:,} articles")
    
    # Show dataset info
    print(f"\nDataset Information:")
    print(f"  Columns: {list(df.columns)}")
    print(f"  Shape: {df.shape}")
    
    # Check for sources
    if 'source' in df.columns:
        source_counts = df['source'].value_counts()
        print(f"\n  Data sources:")
        for source, count in source_counts.items():
            print(f"    {source}: {count:,} ({count/len(df)*100:.1f}%)")
    
    # Check for required columns
    if 'label' not in df.columns:
        print("\nERROR: 'label' column not found!")
        return None
    
    # Create content column by combining title and text
    print("\nCombining title and text columns...")
    
    if 'title' in df.columns and 'text' in df.columns:
        df['content'] = df['title'].fillna('') + ' ' + df['text'].fillna('')
    elif 'text' in df.columns:
        df['content'] = df['text'].fillna('')
    elif 'title' in df.columns:
        df['content'] = df['title'].fillna('')
    else:
        print("ERROR: No 'title' or 'text' column found!")
        return None
    
    print(f"✓ Created content column")
    
    # Analyze and filter text quality
    df, quality_stats = analyze_text_quality(df)
    
    # Balance sources if requested
    if balance_sources_flag and 'source' in df.columns:
        df = balance_sources(df)
    
    # Clean the content
    print("\n" + "="*60)
    print("CLEANING TEXT DATA")
    print("="*60)
    print(f"  ✓ Converting to lowercase")
    print(f"  ✓ Removing URLs, emails, HTML tags")
    print(f"  ✓ Removing special characters and numbers")
    print(f"  ✓ {'Removing' if remove_stopwords else 'Keeping'} stopwords")
    print(f"  ✓ Normalizing whitespace")
    
    print("\nProcessing articles...")
    df['cleaned_content'] = df['content'].apply(
        lambda x: clean_text(x, remove_stopwords=remove_stopwords)
    )
    print("✓ Text cleaning completed")
    
    # Remove empty entries after cleaning
    print("\nFiltering cleaned articles...")
    before_filter = len(df)
    
    # Keep only articles with at least 15 words after cleaning (raised from 10)
    df['word_count'] = df['cleaned_content'].str.split().str.len()
    df = df[df['word_count'] >= 15]
    df = df.drop('word_count', axis=1)
    
    after_filter = len(df)
    removed = before_filter - after_filter
    
    if removed > 0:
        print(f"✓ Removed {removed:,} articles (too short after cleaning)")
    
    # Show statistics
    print("\n" + "="*60)
    print("PREPROCESSING STATISTICS")
    print("="*60)
    print(f"Initial articles:      {initial_count:,}")
    print(f"After quality filter:  {quality_stats['after_filtering']:,}")
    print(f"After cleaning filter: {len(df):,}")
    print(f"Total removed:         {initial_count - len(df):,} ({(initial_count - len(df))/initial_count*100:.1f}%)")
    
    print(f"\nFinal class distribution:")
    fake_count = sum(df['label'] == 0)
    real_count = sum(df['label'] == 1)
    print(f"  Fake (0): {fake_count:,} ({fake_count/len(df)*100:.1f}%)")
    print(f"  Real (1): {real_count:,} ({real_count/len(df)*100:.1f}%)")
    
    if 'source' in df.columns:
        print(f"\nFinal source distribution:")
        for source in df['source'].unique():
            source_df = df[df['source'] == source]
            print(f"  {source}: {len(source_df):,} ({len(source_df)/len(df)*100:.1f}%)")
            print(f"    Fake: {sum(source_df['label'] == 0):,}, Real: {sum(source_df['label'] == 1):,}")
    
    # Show sample cleaned text from each source
    print("\n" + "="*60)
    print("SAMPLE PREPROCESSED TEXT")
    print("="*60)
    
    # Show fake sample
    print("\n[FAKE NEWS SAMPLE]")
    fake_sample = df[df['label'] == 0].iloc[0]
    if 'source' in df.columns:
        print(f"Source: {fake_sample['source']}")
    print(f"Original: {fake_sample.get('content', '')[:200]}...")
    print(f"Cleaned:  {fake_sample['cleaned_content'][:200]}...")
    
    # Show real sample
    print("\n[REAL NEWS SAMPLE]")
    real_sample = df[df['label'] == 1].iloc[0]
    if 'source' in df.columns:
        print(f"Source: {real_sample['source']}")
    print(f"Original: {real_sample.get('content', '')[:200]}...")
    print(f"Cleaned:  {real_sample['cleaned_content'][:200]}...")
    
    # Calculate text statistics
    avg_original = df['content'].str.len().mean()
    avg_cleaned = df['cleaned_content'].str.len().mean()
    avg_words = df['cleaned_content'].str.split().str.len().mean()
    
    print("\n" + "="*60)
    print("TEXT LENGTH STATISTICS")
    print("="*60)
    print(f"Average original text length:  {avg_original:.0f} characters")
    print(f"Average cleaned text length:   {avg_cleaned:.0f} characters")
    print(f"Average word count (cleaned):  {avg_words:.0f} words")
    print(f"Text reduction:                {(1 - avg_cleaned/avg_original)*100:.1f}%")
    
    # Save preprocessed data
    print(f"\n{'='*60}")
    print("SAVING PREPROCESSED DATA")
    print("="*60)
    
    # Keep necessary columns
    columns_to_save = ['cleaned_content', 'label']
    
    # Keep source if available
    if 'source' in df.columns:
        columns_to_save.append('source')
    
    # Add original columns for reference
    if 'title' in df.columns:
        columns_to_save.append('title')
    if 'text' in df.columns:
        columns_to_save.append('text')
    
    df_to_save = df[columns_to_save]
    df_to_save.to_csv(output_file, index=False)
    
    print(f"✓ Saved {len(df_to_save):,} preprocessed articles to: {output_file}")
    
    # Save preprocessing metadata
    metadata = {
        'total_articles': int(len(df)),
        'fake_articles': int(fake_count),
        'real_articles': int(real_count),
        'initial_articles': int(initial_count),
        'removed_articles': int(initial_count - len(df)),
        'avg_word_count': float(avg_words),
        'sources': df['source'].value_counts().to_dict() if 'source' in df.columns else {},
        'preprocessing_params': {
            'remove_stopwords': remove_stopwords,
            'min_words_after_cleaning': 15,
            'min_initial_length': 100
        }
    }
    
    # Convert numpy types to Python types for JSON serialization
    if 'sources' in metadata:
        metadata['sources'] = {k: int(v) for k, v in metadata['sources'].items()}
    
    with open('data/preprocessing_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=4)
    
    print(f"✓ Saved metadata to: data/preprocessing_metadata.json")
    
    print("\n" + "="*60)
    print("✓ PREPROCESSING COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f"Output file: {output_file}")
    print(f"Total articles: {len(df):,}")
    print(f"Ready for model training!")
    
    print("\n" + "="*60)
    print("NEXT STEP")
    print("="*60)
    print("Run: python train_models_balanced.py")
    print("="*60)
    
    return df

if __name__ == "__main__":
    print("\n" + "="*60)
    print("FAKE NEWS DATA PREPROCESSING")
    print("="*60)
    print("This will clean and prepare text for model training")
    
    # Check if raw data exists
    if not os.path.exists('data/fakenews_dataset.csv'):
        print("\nERROR: Raw dataset not found!")
        print("Please run: python fetch_data.py")
        exit(1)
    
    # Check if preprocessed data already exists
    if os.path.exists('data/preprocessed_data.csv'):
        response = input("\nPreprocessed data already exists. Overwrite? (y/n): ").lower()
        if response != 'y':
            print("\nUsing existing preprocessed data.")
            df = pd.read_csv('data/preprocessed_data.csv')
            print(f"Total articles: {len(df):,}")
            print(f"Fake: {sum(df['label'] == 0):,}, Real: {sum(df['label'] == 1):,}")
            
            if 'source' in df.columns:
                print(f"\nSources: {', '.join(df['source'].unique())}")
            
            print("\n✓ You can now run: python train_models_balanced.py")
            exit(0)
    
    # Ask about source balancing
    print("\n" + "="*60)
    print("PREPROCESSING OPTIONS")
    print("="*60)
    print("\nDo you want to balance data sources?")
    print("(This prevents one source from dominating the dataset)")
    balance = input("Balance sources? (y/n, default=n): ").lower() == 'y'
    
    # Preprocess the dataset
    df = preprocess_dataset(
        input_file='data/fakenews_dataset.csv',
        output_file='data/preprocessed_data.csv',
        remove_stopwords=True,
        balance_sources_flag=balance
    )
    
    if df is not None:
        print("\n✓ Success! Data is ready for training.")
    else:
        print("\n✗ Preprocessing failed. Please check the errors above.")