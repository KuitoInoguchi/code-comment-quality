import os
import argparse
import pandas as pd
from sklearn.model_selection import train_test_split

def main():
    parser = argparse.ArgumentParser(description="Split annotated dataset into train, valid, and test sets")
    parser.add_argument("--input_file", type=str, default="data/annotated/dataset.csv", help="Input annotated CSV file")
    parser.add_argument("--output_dir", type=str, default="data/processed/", help="Output directory for the splits")
    parser.add_argument("--train_ratio", type=float, default=0.8, help="Ratio of training data")
    parser.add_argument("--val_ratio", type=float, default=0.1, help="Ratio of validation data")
    
    args = parser.parse_args()
    
    print(f"Loading annotated data from {args.input_file}...")
    try:
        df = pd.read_csv(args.input_file)
    except FileNotFoundError:
        print(f"File not found: {args.input_file}. Please run llm_annotate.py first.")
        return
        
    print(f"Total samples: {len(df)}")
    
    # Stratified split to maintain label distribution
    train_df, temp_df = train_test_split(
        df, 
        test_size=(1.0 - args.train_ratio), 
        random_state=42, 
        stratify=df['label']
    )
    
    test_ratio = 1.0 - args.train_ratio - args.val_ratio
    relative_val_ratio = args.val_ratio / (args.val_ratio + test_ratio)
    
    val_df, test_df = train_test_split(
        temp_df, 
        train_size=relative_val_ratio, 
        random_state=42, 
        stratify=temp_df['label']
    )
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    train_path = os.path.join(args.output_dir, "train.csv")
    val_path = os.path.join(args.output_dir, "valid.csv")
    test_path = os.path.join(args.output_dir, "test.csv")
    
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    print(f"Data split successful:")
    print(f"Train: {len(train_df)} samples -> {train_path}")
    print(f"Valid: {len(val_df)} samples -> {val_path}")
    print(f"Test: {len(test_df)} samples -> {test_path}")

if __name__ == "__main__":
    main()
