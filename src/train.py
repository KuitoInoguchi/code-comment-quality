import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from collections import Counter
import pandas as pd

from dataset import CodeCommentDataset
from model import DualEncoderModel

def calculate_class_weights(dataset):
    """
    根据训练集标签分布计算类别权重，用于应对类别不平衡问题。
    使用常见的反比加权法：weight = total_samples / (num_classes * class_samples)
    """
    labels = [sample['label'].item() for sample in dataset]
    count = Counter(labels)
    total = len(labels)
    num_classes = len(count)
    
    weights = []
    # 确保权重按照类别 0, 1, 2, 3 的顺序排列 (A, B, C, D)
    for i in range(num_classes):
        class_count = count.get(i, 1) # 防止除零
        w = total / (num_classes * class_count)
        weights.append(w)
        
    return torch.tensor(weights, dtype=torch.float)

def train_model(data_path, epochs=10, batch_size=16, learning_rate=1e-3, save_dir="../outputs/checkpoints"):
    # 1. 设置设备 (GPU/CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前使用的计算设备: {device}")
    
    # 2. 准备数据集
    print("正在加载和处理数据集...")
    full_dataset = CodeCommentDataset(data_path)
    
    # 划分训练集 (80%) 和验证集 (20%)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # 获取词表大小
    code_vocab_size = len(full_dataset.code_vocab)
    comment_vocab_size = len(full_dataset.comment_vocab)
    print(f"训练集大小: {train_size}, 验证集大小: {val_size}")
    print(f"Code 词表大小: {code_vocab_size}, Comment 词表大小: {comment_vocab_size}")

    # 3. 初始化模型
    model = DualEncoderModel(code_vocab_size=code_vocab_size, comment_vocab_size=comment_vocab_size)
    model = model.to(device)
    
    # 4. 定义损失函数和优化器
    # 解决类别不平衡（加分项）：计算并在 Loss 中加入权重
    class_weights = calculate_class_weights(train_dataset).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # 用于保存最优模型
    os.makedirs(save_dir, exist_ok=True)
    best_val_acc = 0.0
    
    # 5. 开始训练循环
    print("开始训练...")
    for epoch in range(epochs):
        # ---------- 训练阶段 ----------
        model.train()
        total_loss = 0.0
        correct_train = 0
        total_train = 0
        
        for batch in train_loader:
            # 数据迁移到 GPU/CPU
            code_inputs = batch['code'].to(device)
            comment_inputs = batch['comment'].to(device)
            labels = batch['label'].to(device)
            
            # 清空梯度
            optimizer.zero_grad()
            
            # 前向传播
            outputs = model(code_inputs, comment_inputs)
            
            # 计算损失
            loss = criterion(outputs, labels)
            
            # 反向传播和优化
            loss.backward()
            optimizer.step()
            
            # 统计训练精度
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()
            
        avg_train_loss = total_loss / len(train_loader)
        train_acc = 100 * correct_train / total_train
        
        # ---------- 验证阶段 ----------
        model.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0
        
        # 验证时不计算梯度，节省内存并加速
        with torch.no_grad():
            for batch in val_loader:
                code_inputs = batch['code'].to(device)
                comment_inputs = batch['comment'].to(device)
                labels = batch['label'].to(device)
                
                outputs = model(code_inputs, comment_inputs)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()
                
        avg_val_loss = val_loss / len(val_loader)
        val_acc = 100 * correct_val / total_val
        
        print(f"Epoch [{epoch+1}/{epochs}] | "
              f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
              f"Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.2f}%")
              
        # 6. 模型保存逻辑
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_path = os.path.join(save_dir, "best_model.pth")
            torch.save(model.state_dict(), save_path)
            print(f"  -> 发现更好的模型，已保存至 {save_path} (Val Acc: {best_val_acc:.2f}%)")

    print("训练结束！")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="训练代码-注释质量评估模型")
    parser.add_argument("--data_path", type=str, default="../data/annotated/dataset.csv", help="已标注的数据集路径")
    parser.add_argument("--epochs", type=int, default=15, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=32, help="批次大小")
    parser.add_argument("--lr", type=float, default=0.001, help="学习率")
    
    args = parser.parse_args()
    
    # 切换当前工作目录到 src 下，以防路径问题
    current_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(current_dir)
    
    train_model(args.data_path, epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr)
