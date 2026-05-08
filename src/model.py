import torch
import torch.nn as nn

class DualEncoderModel(nn.Module):
    """
    基于双分支 BiLSTM 的代码-注释质量评估模型
    """
    def __init__(self, 
                 code_vocab_size, 
                 comment_vocab_size, 
                 embed_dim=128, 
                 hidden_dim=128, 
                 num_classes=4, 
                 dropout=0.3):
        super(DualEncoderModel, self).__init__()
        
        # 1. 词嵌入层 (Word Embedding)
        # 为代码和注释分别学习独立的词向量，因为它们的词汇分布差异很大
        self.code_embedding = nn.Embedding(num_embeddings=code_vocab_size, embedding_dim=embed_dim, padding_idx=0)
        self.comment_embedding = nn.Embedding(num_embeddings=comment_vocab_size, embedding_dim=embed_dim, padding_idx=0)
        
        # 2. 特征提取层 (BiLSTM)
        # batch_first=True 表示输入张量的 shape 为 [batch_size, seq_len, input_size]
        self.code_lstm = nn.LSTM(input_size=embed_dim, 
                                 hidden_size=hidden_dim, 
                                 num_layers=1, 
                                 batch_first=True, 
                                 bidirectional=True)
                                 
        self.comment_lstm = nn.LSTM(input_size=embed_dim, 
                                    hidden_size=hidden_dim, 
                                    num_layers=1, 
                                    batch_first=True, 
                                    bidirectional=True)
        
        # BiLSTM 的输出维度是 hidden_dim * 2
        lstm_out_dim = hidden_dim * 2
        
        # 3. 分类头 (Classification Head)
        # 我们采用进阶的融合方式：拼接 [u, v, |u-v|, u*v]
        # 这样融合后的特征维度是 4 * lstm_out_dim
        fusion_dim = lstm_out_dim * 4
        
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, code_seq, comment_seq):
        """
        前向传播函数
        code_seq: [batch_size, code_seq_len]
        comment_seq: [batch_size, comment_seq_len]
        """
        # --- 步骤 1：获取 Embedding ---
        # shape: [batch_size, seq_len, embed_dim]
        code_emb = self.code_embedding(code_seq)
        comment_emb = self.comment_embedding(comment_seq)
        
        # --- 步骤 2：BiLSTM 特征提取 ---
        # LSTM 返回 output 和 (h_n, c_n)
        # h_n shape: [num_layers * num_directions, batch_size, hidden_dim]
        _, (code_h_n, _) = self.code_lstm(code_emb)
        _, (comment_h_n, _) = self.comment_lstm(comment_emb)
        
        # 取 BiLSTM 最后时刻的隐藏状态 (拼接正向和反向)
        # code_h_n[-2,:,:] 是正向最后状态，code_h_n[-1,:,:] 是反向最后状态
        u = torch.cat((code_h_n[-2,:,:], code_h_n[-1,:,:]), dim=1)       # 提取代码特征向量
        v = torch.cat((comment_h_n[-2,:,:], comment_h_n[-1,:,:]), dim=1) # 提取注释特征向量
        
        # --- 步骤 3：特征融合 (Fusion) ---
        # 计算特征间的差异和交互
        diff = torch.abs(u - v)  # 绝对差值
        prod = u * v             # 逐元素乘积
        
        # 拼接在一起 [batch_size, lstm_out_dim * 4]
        merged = torch.cat((u, v, diff, prod), dim=1)
        
        # --- 步骤 4：分类 ---
        # 输出 shape: [batch_size, num_classes]
        logits = self.classifier(merged)
        
        return logits

if __name__ == "__main__":
    # 简单的本地单元测试 (Automated Test from Verification Plan)
    batch_size = 4
    code_seq_len = 100
    comment_seq_len = 50
    code_vocab_size = 5000
    comment_vocab_size = 3000
    
    # 模拟输入：随机生成词索引
    dummy_code = torch.randint(0, code_vocab_size, (batch_size, code_seq_len))
    dummy_comment = torch.randint(0, comment_vocab_size, (batch_size, comment_seq_len))
    
    # 初始化模型
    model = DualEncoderModel(code_vocab_size, comment_vocab_size)
    print("模型结构：\n", model)
    
    # 执行前向传播
    output = model(dummy_code, dummy_comment)
    
    print("\n--- 单元测试结果 ---")
    print(f"输入 Code Shape: {dummy_code.shape}")
    print(f"输入 Comment Shape: {dummy_comment.shape}")
    print(f"输出 Logits Shape: {output.shape} (预期: [{batch_size}, 4])")
    
    if output.shape == (batch_size, 4):
        print("Model forward pass passed! No errors and shape is correct.")
    else:
        print("Model output shape is incorrect.")
