import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from collections import Counter
import re

def tokenize(text):
    """
    简单的分词函数：全部转小写，并用正则表达式提取字母数字序列。
    对于代码和注释，这是一种最基础且有效的处理方式。
    """
    if not isinstance(text, str):
        return []
    text = text.lower()
    # 提取所有由字母和数字组成的单词
    tokens = re.findall(r'\w+', text)
    return tokens

class Vocabulary:
    """
    词表管理类：负责统计词频，建立 token 到 index 的映射。
    """
    def __init__(self, min_freq=2):
        self.min_freq = min_freq
        self.word2idx = {'<PAD>': 0, '<UNK>': 1}
        self.idx2word = {0: '<PAD>', 1: '<UNK>'}
        self.idx = 2

    def build(self, texts):
        counter = Counter()
        for text in texts:
            tokens = tokenize(text)
            counter.update(tokens)
            
        for word, count in counter.items():
            if count >= self.min_freq:
                self.word2idx[word] = self.idx
                self.idx2word[self.idx] = word
                self.idx += 1

    def encode(self, text, max_len=None):
        """
        将一段文本转换为 index 列表，并进行截断或填充
        """
        tokens = tokenize(text)
        indices = [self.word2idx.get(w, self.word2idx['<UNK>']) for w in tokens]
        
        if max_len is not None:
            if len(indices) >= max_len:
                # 截断
                indices = indices[:max_len]
            else:
                # 填充 <PAD>
                indices = indices + [self.word2idx['<PAD>']] * (max_len - len(indices))
                
        return indices
        
    def __len__(self):
        return len(self.word2idx)

class CodeCommentDataset(Dataset):
    """
    PyTorch Dataset，用于加载代码和注释数据
    """
    def __init__(self, csv_file, code_vocab=None, comment_vocab=None, max_code_len=100, max_comment_len=50):
        self.data = pd.read_csv(csv_file)
        self.max_code_len = max_code_len
        self.max_comment_len = max_comment_len
        
        # 标签映射字典
        self.label_map = {'A': 0, 'B': 1, 'C': 2, 'D': 3}
        
        # 过滤掉标签不合法的异常数据
        self.data = self.data[self.data['label'].isin(self.label_map.keys())]
        
        # 如果没有传入词表，则在这里构建词表
        if code_vocab is None:
            self.code_vocab = Vocabulary(min_freq=2)
            self.code_vocab.build(self.data['code'].tolist())
        else:
            self.code_vocab = code_vocab
            
        if comment_vocab is None:
            self.comment_vocab = Vocabulary(min_freq=2)
            self.comment_vocab.build(self.data['comment'].tolist())
        else:
            self.comment_vocab = comment_vocab

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        code_text = row['code']
        comment_text = row['comment']
        label_str = row['label']
        
        # 文本转索引序列
        code_indices = self.code_vocab.encode(code_text, max_len=self.max_code_len)
        comment_indices = self.comment_vocab.encode(comment_text, max_len=self.max_comment_len)
        
        # 转换为张量
        code_tensor = torch.tensor(code_indices, dtype=torch.long)
        comment_tensor = torch.tensor(comment_indices, dtype=torch.long)
        label_tensor = torch.tensor(self.label_map[label_str], dtype=torch.long)
        
        return {
            'code': code_tensor,
            'comment': comment_tensor,
            'label': label_tensor
        }

if __name__ == "__main__":
    # 简单的本地测试逻辑
    import os
    test_csv = "../data/annotated/dataset.csv"
    if os.path.exists(test_csv):
        print(f"找到 {test_csv}，开始测试 Dataset...")
        dataset = CodeCommentDataset(test_csv)
        print(f"数据集大小: {len(dataset)}")
        print(f"代码词表大小: {len(dataset.code_vocab)}")
        print(f"注释词表大小: {len(dataset.comment_vocab)}")
        
        sample = dataset[0]
        print(f"第一条数据的代码 Tensor shape: {sample['code'].shape}")
        print(f"第一条数据的注释 Tensor shape: {sample['comment'].shape}")
        print(f"第一条数据的标签: {sample['label']}")
    else:
        print(f"未找到 {test_csv}，请先运行数据流水线脚本生成数据。")
