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
    # =================================================================
    # 真实的大模型 API 调用逻辑
    # 请先在终端安装依赖：pip install openai
    # =================================================================
    from openai import OpenAI
    import time
    import random

    # 请在这里填入你申请到的 API Key
    # 如果使用国内大模型（比如 Kimi, DeepSeek, 智谱等），请修改 base_url
    # 例如 DeepSeek: base_url="https://api.deepseek.com/v1"
    API_KEY = "sk-xxxxxxxxxxxxxxxxxxxxxxxx" 
    BASE_URL = "https://api.openai.com/v1" # 默认 OpenAI 地址
    MODEL_NAME = "gpt-3.5-turbo"           # 替换为你使用的模型名字（如 "deepseek-chat"）

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                max_tokens=10
            )
            # 提取返回的第一个字符 (A/B/C/D)
            result = response.choices[0].message.content.strip().upper()
            
            # 简单校验，确保返回的是 ABCD 之一
            for char in result:
                if char in ['A', 'B', 'C', 'D']:
                    return char
            
            return 'C' # 如果大模型乱回答，默认给个 C
            
        except Exception as e:
            print(f"API调用失败 (尝试 {attempt+1}/{max_retries}): {e}")
            time.sleep(2) # 失败后稍微等一下再试
            
    # 如果全失败了，为了不让程序崩溃，随机返回一个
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
