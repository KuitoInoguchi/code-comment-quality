import os
import argparse
import re
from datasets import load_from_disk

def clean_docstring(text):
    if not text:
        return ""
    # Basic cleaning
    text = re.sub(r'^\s*$', '', text)
    return text.strip()

def is_valid_pair(example):
    docstring = example.get('func_documentation_string', '')
    if not docstring:
        return False
    # Check if docstring has at least 3 words
    words = docstring.split()
    if len(words) < 3:
        return False
    # Check if code is not too long (e.g., > 2000 chars) to avoid OOM in CodeBERT
    code = example.get('func_code_string', '')
    if len(code) > 2000 or len(code) < 10:
        return False
    return True

def main():
    parser = argparse.ArgumentParser(description="Clean CodeSearchNet dataset")
    parser.add_argument("--input_dir", type=str, default="data/raw/codesearchnet_python", help="Input directory containing raw datasets")
    parser.add_argument("--output_dir", type=str, default="data/cleaned/codesearchnet_python", help="Output directory to save cleaned dataset")
    
    args = parser.parse_args()
    
    print(f"Loading raw dataset from {args.input_dir}...")
    dataset = load_from_disk(args.input_dir)
    print("Original dataset:", dataset)
    
    print("Filtering and cleaning dataset...")
    cleaned_dataset = dataset.filter(is_valid_pair)
    
    def map_clean(example):
        example['cleaned_docstring'] = clean_docstring(example['func_documentation_string'])
        return example
        
    cleaned_dataset = cleaned_dataset.map(map_clean)
    print("Cleaned dataset:", cleaned_dataset)
    
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Saving cleaned dataset to {args.output_dir}...")
    cleaned_dataset.save_to_disk(args.output_dir)
    print("Done!")

if __name__ == "__main__":
    main()
