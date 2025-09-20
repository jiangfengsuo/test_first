import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import Counter
import random
import os
import pandas as pd

class Word2Vec(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super(Word2Vec, self).__init__()
        # 中心词嵌入矩阵
        self.center_embeddings = nn.Embedding(vocab_size, embedding_dim)
        # 上下文词嵌入矩阵
        self.context_embeddings = nn.Embedding(vocab_size, embedding_dim)
        
        # 初始化权重
        self.center_embeddings.weight.data.uniform_(-1, 1)
        self.context_embeddings.weight.data.uniform_(-1, 1)
        
    def forward(self, center_word, context_word, negative_samples):
        # 获取中心词嵌入
        center_embed = self.center_embeddings(center_word)  # (batch_size, embedding_dim)
        
        # 获取上下文词嵌入
        context_embed = self.context_embeddings(context_word)  # (batch_size, embedding_dim)
        
        # 正样本损失 (点积 + sigmoid)
        positive_dot = torch.sum(center_embed * context_embed, dim=1)  # (batch_size,)
        positive_loss = nn.functional.binary_cross_entropy_with_logits(
            positive_dot, torch.ones_like(positive_dot)
        )
        
        # 负样本损失
        negative_embeds = self.context_embeddings(negative_samples)  # (batch_size, num_neg, embedding_dim)
        negative_dots = torch.bmm(negative_embeds, center_embed.unsqueeze(2)).squeeze(2)  # (batch_size, num_neg)
        negative_loss = nn.functional.binary_cross_entropy_with_logits(
            negative_dots, torch.zeros_like(negative_dots)
        )
        
        # 总损失
        total_loss = (positive_loss + negative_loss) / 2
        return total_loss

def read_text_from_tsv(tsv_path, text_column="text", sep='\t'):
    """从TSV文件读取文本内容（制表符分隔）"""
    if not os.path.exists(tsv_path):
        raise FileNotFoundError(f"TSV文件不存在: {tsv_path}")
    
    # 读取TSV文件（sep='\t'指定制表符分隔）
    df = pd.read_csv(tsv_path, sep=sep)
    
    # 检查指定的文本列是否存在
    if text_column not in df.columns:
        raise ValueError(f"TSV文件中不存在列: {text_column}，可用列名: {df.columns.tolist()}")
    
    # 提取文本列，过滤空值，并合并成一个字符串（每行文本用空格分隔）
    texts = df[text_column].dropna().astype(str)
    combined_text = " ".join(texts.tolist())
    
    print(f"从TSV文件提取了 {len(texts)} 条文本，总长度: {len(combined_text)} 字符")
    return combined_text

def preprocess_text(text, window_size=2, min_count=5, vocab_save_path=None):
    """预处理文本，生成训练数据，并可选保存词汇表"""
    # 简单分词（实际应用中可能需要更复杂的分词）
    words = text.lower().split()
    
    # 过滤低频词
    word_counts = Counter(words)
    vocab = [word for word, count in word_counts.items() if count >= min_count]
    word_to_idx = {word: i for i, word in enumerate(vocab)}
    vocab_size = len(vocab)
    
    # 如果指定了保存路径，将词汇表写入文件
    if vocab_save_path:
        with open(vocab_save_path, 'w', encoding='utf-8') as f:
            # 每行一个词，格式: 词 词频
            for word in vocab:
                f.write(f"{word} {word_counts[word]}\n")
        print(f"词汇表已保存到: {vocab_save_path}")
    
    # 生成训练样本
    training_data = []
    for i, word in enumerate(words):
        if word not in word_to_idx:
            continue
        center_idx = word_to_idx[word]
        
        # 上下文窗口
        start = max(0, i - window_size)
        end = min(len(words), i + window_size + 1)
        
        for j in range(start, end):
            if j != i and words[j] in word_to_idx:
                context_idx = word_to_idx[words[j]]
                training_data.append((center_idx, context_idx))
    
    # 构建负采样分布（基于词频的0.75次方）
    frequencies = np.array([word_counts[word] for word in vocab])
    negative_probs = frequencies **0.75
    negative_probs /= negative_probs.sum()
    
    return training_data, word_to_idx, vocab_size, negative_probs

def train_word2vec_from_tsv(tsv_path, embedding_dim=100, window_size=2, min_count=5,
                           num_epochs=10, batch_size=32, num_neg=5, lr=0.001,
                           vocab_save_path="vocab.txt", vec_save_path="word2vec_vectors.txt",
                           text_column="text"):
    """从TSV文件读取数据并训练Word2Vec模型，同时生成词向量文件"""
    # 从TSV文件读取文本
    text = read_text_from_tsv(tsv_path, text_column=text_column)
    print(f"成功读取TSV文件，文本长度: {len(text)} 字符")
    
    # 预处理数据（会生成词汇表文件）
    training_data, word_to_idx, vocab_size, negative_probs = preprocess_text(
        text, window_size, min_count, vocab_save_path
    )
    
    print(f"词汇表大小: {vocab_size}, 训练样本数: {len(training_data)}")
    
    # 初始化模型、优化器
    model = Word2Vec(vocab_size, embedding_dim)
    # 如果有GPU则使用GPU加速
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # 训练循环
    for epoch in range(num_epochs):
        total_loss = 0
        random.shuffle(training_data)
        
        for i in range(0, len(training_data), batch_size):
            batch = training_data[i:i+batch_size]
            if not batch:
                continue
                
            # 准备批次数据并移到设备上
            center_words = torch.tensor([x[0] for x in batch], dtype=torch.long).to(device)
            context_words = torch.tensor([x[1] for x in batch], dtype=torch.long).to(device)
            
            # 负采样
            neg_samples = np.random.choice(
                vocab_size, size=(len(batch), num_neg), 
                p=negative_probs
            )
            neg_samples = torch.tensor(neg_samples, dtype=torch.long).to(device)
            
            # 前向传播和损失计算
            loss = model(center_words, context_words, neg_samples)
            
            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {total_loss/len(training_data):.4f}")
    
    # 获取训练好的词向量
    word_vectors = model.center_embeddings.weight.detach().cpu().numpy()
    
    # 生成词向量文件
    idx_to_word = {v: k for k, v in word_to_idx.items()}
    with open(vec_save_path, 'w', encoding='utf-8') as f:
        # 第一行写入：总词数 向量维度
        f.write(f"{vocab_size} {embedding_dim}\n")
        # 遍历每个词，写入词和对应的向量
        for idx in range(vocab_size):
            word = idx_to_word[idx]
            vec = word_vectors[idx]
            # 将向量转为字符串（保留4位小数）
            vec_str = " ".join([f"{x:.4f}" for x in vec])
            f.write(f"{word} {vec_str}\n")
    
    print(f"词向量文件已保存到: {vec_save_path}")
    return word_vectors, word_to_idx

# 使用示例
if __name__ == "__main__":
    # TSV文件路径（请替换为你的实际文件路径）
    tsv_file = "./SST-2/train.tsv"
    
    # 训练Word2Vec模型
    word_vectors, word_to_idx = train_word2vec_from_tsv(
        tsv_path=tsv_file,
        embedding_dim=50,         # 词向量维度
        window_size=2,            # 上下文窗口大小
        min_count=5,              # 最低词频阈值
        num_epochs=20,            # 训练轮数
        batch_size=32,            # 批次大小
        num_neg=5,                # 每个正样本对应的负样本数
        lr=0.001,                 # 学习率
        vocab_save_path="vocab_train.txt",  # 词汇表保存路径
        vec_save_path="word2vec_vectors.txt",# 词向量保存路径
        text_column="sentence"    # TSV中存储文本的列名
    )
    
    # 查看部分结果
    idx_to_word = {v: k for k, v in word_to_idx.items()}
    print("\n部分词汇及其向量（前5维）:")
    # 随机展示5个词的向量
    sample_indices = random.sample(list(idx_to_word.keys()), min(5, len(idx_to_word)))
    for idx in sample_indices:
        word = idx_to_word[idx]
        vec = word_vectors[idx]
        print(f"{word}: {vec[:5]}...")
