import os
import argparse
import pandas as pd
from datasets import load_from_disk
from tqdm import tqdm

def mock_llm_call(code, comment):
    """
    Mock LLM call. Replace this with actual OpenAI/Gemini API calls.
    """
    prompt = f"""
    You are an expert code reviewer. Grade the following code comment pair into A, B, C, or D.
    A: Correct, clear, easy to understand.
    B: Correct but minimal/verbose.
    C: Unclear explanation.
    D: Outdated/Irrelevant/Wrong.
    
    Code:
    {code}
    
    Comment:
    {comment}
    
    Reply ONLY with a single character A, B, C, or D.
    """
    # TODO: Replace the following logic with actual API request
    import random
    return random.choice(['A', 'B', 'C', 'D'])

def main():
    parser = argparse.ArgumentParser(description="Annotate code-comment pairs using an LLM")
    parser.add_argument("--input_dir", type=str, default="data/cleaned/codesearchnet_python", help="Input cleaned dataset directory")
    parser.add_argument("--output_file", type=str, default="data/annotated/dataset.csv", help="Output CSV file for annotated data")
    parser.add_argument("--sample_size", type=int, default=1000, help="Number of samples to annotate")
    
    args = parser.parse_args()
    
    print(f"Loading cleaned dataset from {args.input_dir}...")
    try:
        dataset = load_from_disk(args.input_dir)
        # Using the train split for sampling if it's a DatasetDict
        train_ds = dataset['train'] if 'train' in dataset else dataset
    except Exception as e:
        print(f"Error loading dataset: {e}. Please ensure the data exists.")
        return
        
    print(f"Sampling {args.sample_size} records...")
    sampled_ds = train_ds.shuffle(seed=42).select(range(min(args.sample_size, len(train_ds))))
    
    results = []
    print("Starting LLM annotation...")
    for item in tqdm(sampled_ds):
        code = item.get('func_code_string', '')
        comment = item.get('cleaned_docstring', '')
        
        # Handle API rate limits, retries, etc. here in production
        label = mock_llm_call(code, comment)
        
        results.append({
            'code': code,
            'comment': comment,
            'label': label,
            'original_url': item.get('func_code_url', '')
        })
        
    df = pd.DataFrame(results)
    
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    df.to_csv(args.output_file, index=False)
    print(f"Annotated dataset saved to {args.output_file}")
    print("Label distribution:")
    print(df['label'].value_counts())

if __name__ == "__main__":
    main()
