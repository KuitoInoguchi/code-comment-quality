import os
import argparse
from datasets import load_dataset

def main():
    parser = argparse.ArgumentParser(description="Download CodeSearchNet dataset")
    parser.add_argument("--language", type=str, default="python", help="Target programming language (e.g., python, java, go)")
    parser.add_argument("--output_dir", type=str, default="data/raw", help="Output directory to save the raw dataset")
    
    args = parser.parse_args()
    
    print(f"Loading CodeSearchNet dataset for language: {args.language}...")
    dataset = load_dataset("code_search_net", args.language)
    
    print("Dataset loaded successfully.")
    print(dataset)
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save the dataset locally
    output_path = os.path.join(args.output_dir, f"codesearchnet_{args.language}")
    print(f"Saving dataset to {output_path}...")
    dataset.save_to_disk(output_path)
    print("Done!")

if __name__ == "__main__":
    main()
