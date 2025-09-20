import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import os
import random
from math import sqrt

# 设置随机种子，保证结果可复现
SEED = 1234
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.backends.cudnn.deterministic = True

class Vocabulary:
    """词汇表类，用于加载预生成的vocab文件"""
    def __init__(self, vocab_path, max_vocab_size=None):
        self.word_to_idx = {}
        self.idx_to_word = {}
        self.word_freq = {}
        
        # 添加特殊标记
        self.PAD_TOKEN = '<pad>'  # 填充标记
        self.UNK_TOKEN = '<unk>'  # 未知词标记
        self.word_to_idx[self.PAD_TOKEN] = 0
        self.word_to_idx[self.UNK_TOKEN] = 1
        self.idx_to_word[0] = self.PAD_TOKEN
        self.idx_to_word[1] = self.UNK_TOKEN
        
        # 加载预生成的vocab文件
        self.load_vocab(vocab_path, max_vocab_size)
        
        self.vocab_size = len(self.word_to_idx)
        print(f"词汇表加载完成，包含 {self.vocab_size} 个词（含特殊标记）")
    
    def load_vocab(self, vocab_path, max_vocab_size):
        """从vocab文件加载词汇表"""
        if not os.path.exists(vocab_path):
            raise FileNotFoundError(f"词汇表文件不存在: {vocab_path}")
        
        with open(vocab_path, 'r', encoding='utf-8') as f:
            for line in f:
                # 假设vocab文件格式: 词 词频
                parts = line.strip().split()
                if len(parts) < 1:
                    continue
                word = parts[0]
                freq = int(parts[1]) if len(parts) > 1 else 0
                
                # 跳过已添加的特殊标记
                if word in [self.PAD_TOKEN, self.UNK_TOKEN]:
                    continue
                
                # 添加到词汇表
                idx = len(self.word_to_idx)
                self.word_to_idx[word] = idx
                self.idx_to_word[idx] = word
                self.word_freq[word] = freq
                
                # 如果达到最大词汇量则停止
                if max_vocab_size and len(self.word_to_idx) >= max_vocab_size:
                    break
    
    def word_to_index(self, word):
        """将词转换为索引，未知词返回UNK的索引"""
        return self.word_to_idx.get(word, self.word_to_idx[self.UNK_TOKEN])
    
    def index_to_word(self, idx):
        """将索引转换为词"""
        return self.idx_to_word.get(idx, self.UNK_TOKEN)

class TextDataset(Dataset):
    """文本数据集类"""
    def __init__(self, texts, labels, vocab, max_len):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx].lower().split()  # 简单分词
        label = self.labels[idx]
        
        # 将文本转换为索引序列
        indices = [self.vocab.word_to_index(word) for word in text]
        
        # 截断或填充到最大长度
        if len(indices) < self.max_len:
            indices += [self.vocab.word_to_index(self.vocab.PAD_TOKEN)] * (self.max_len - len(indices))
        else:
            indices = indices[:self.max_len]
        
        return {
            'text': torch.tensor(indices, dtype=torch.long),
            'label': torch.tensor(label, dtype=torch.long)
        }

class BiLSTMClassifier(nn.Module):
    """BiLSTM文本分类模型（支持加载预训练Word2Vec词向量）"""
    # 修正：添加vocab作为参数
    def __init__(self, vocab, vocab_size, embedding_dim, hidden_dim, output_dim, n_layers, 
                 bidirectional, dropout, pad_idx, pretrained_embeds=None):
        super().__init__()
        # 保存vocab引用
        self.vocab = vocab
        
        # 嵌入层
        self.embedding = nn.Embedding(
            vocab_size, 
            embedding_dim, 
            padding_idx=pad_idx
        )
        
        # 关键：加载预训练词向量（若提供）
        if pretrained_embeds is not None:
            # 将预训练向量赋值给嵌入层权重
            self.embedding.weight.data.copy_(pretrained_embeds)
            # 固定PAD和UNK的向量（使用传入的vocab参数）
            self.embedding.weight.data[pad_idx] = torch.zeros(embedding_dim)  # PAD向量设为全0
            self.embedding.weight.data[vocab.word_to_index(vocab.UNK_TOKEN)] = torch.randn(embedding_dim)  # UNK向量随机初始化
        
        # BiLSTM层
        self.rnn = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=n_layers,
            bidirectional=bidirectional,
            dropout=dropout if n_layers > 1 else 0,
            batch_first=True  # 使得输入形状为 (batch_size, seq_len, embedding_dim)
        )
        
        # 全连接层（双向LSTM的输出维度是2*hidden_dim）
        self.fc = nn.Linear(hidden_dim * 2 if bidirectional else hidden_dim, output_dim)
        
        # Dropout层
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, text):
        # text形状: (batch_size, seq_len) 
        
        # 嵌入层输出: (batch_size, seq_len, embedding_dim)
        embedded = self.dropout(self.embedding(text))
        
        # LSTM输出: 
        # output形状: (batch_size, seq_len, hidden_dim * num_directions)
        # hidden形状: (num_layers * num_directions, batch_size, hidden_dim)
        # cell形状: 同hidden
        output, (hidden, cell) = self.rnn(embedded)
        
        # 对于双向LSTM，我们拼接最后一层的两个方向的隐藏状态
        if self.rnn.bidirectional:
            hidden = self.dropout(torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1))
        else:
            hidden = self.dropout(hidden[-1,:,:])
        
        # 全连接层输出: (batch_size, output_dim)
        return self.fc(hidden)

def load_pretrained_word2vec(vec_path, vocab, embedding_dim):
    """加载预训练的Word2Vec词向量（.txt格式）"""
    if not os.path.exists(vec_path):
        raise FileNotFoundError(f"预训练词向量文件不存在: {vec_path}")
    
    # 初始化嵌入矩阵（默认随机初始化）
    pretrained_embeds = torch.randn(vocab.vocab_size, embedding_dim)
    # 记录成功加载的词向量数量
    loaded_count = 0
    
    with open(vec_path, 'r', encoding='utf-8') as f:
        # 读取首行（词数和维度），验证维度是否匹配
        first_line = f.readline().strip()
        if not first_line:
            raise ValueError("词向量文件格式错误：首行不能为空")
        
        vec_vocab_size, vec_dim = map(int, first_line.split())
        if vec_dim != embedding_dim:
            raise ValueError(f"预训练词向量维度（{vec_dim}）与模型嵌入维度（{embedding_dim}）不匹配")
        
        # 遍历后续每行，加载词和对应的向量
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split()
            word = parts[0]  # 第一个元素是词
            vec_values = list(map(float, parts[1:]))  # 后续元素是向量值
            
            # 检查向量维度是否正确
            if len(vec_values) != vec_dim:
                print(f"警告：词 '{word}' 的向量维度错误，跳过")
                continue
            
            # 若当前词在词汇表中，更新嵌入矩阵
            if word in vocab.word_to_idx:
                word_idx = vocab.word_to_idx[word]
                pretrained_embeds[word_idx] = torch.tensor(vec_values, dtype=torch.float)
                loaded_count += 1
    
    print(f"成功加载 {loaded_count}/{vocab.vocab_size} 个词的预训练向量（含特殊标记）")
    return pretrained_embeds

def accuracy_score_custom(y_true, y_pred):
    """自定义准确率计算函数"""
    if len(y_true) != len(y_pred):
        raise ValueError("真实标签和预测标签长度必须一致")
    
    correct = sum(1 for true, pred in zip(y_true, y_pred) if true == pred)
    return correct / len(y_true)

def load_tsv_data(file_path, text_col, label_col, sep='\t'):
    """加载TSV文件数据"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    # 读取TSV文件
    df = pd.read_csv(file_path, sep=sep)
    
    # 检查列是否存在
    if text_col not in df.columns:
        raise ValueError(f"文件 {file_path} 中不存在文本列: {text_col}")
    if label_col not in df.columns:
        raise ValueError(f"文件 {file_path} 中不存在标签列: {label_col}")
    
    # 提取文本和标签
    texts = df[text_col].dropna().astype(str).tolist()
    labels = df[label_col].dropna().astype(int).tolist()
    
    print(f"从 {os.path.basename(file_path)} 加载了 {len(texts)} 条数据")
    return texts, labels

def train_model(model, train_loader, val_loader, criterion, optimizer, device, num_epochs, freeze_embedding=False):
    """训练模型（支持冻结嵌入层）"""
    # 可选：冻结嵌入层（仅训练LSTM和全连接层）
    if freeze_embedding:
        for param in model.embedding.parameters():
            param.requires_grad = False
        print("已冻结嵌入层，不更新预训练词向量")
    else:
        print("未冻结嵌入层，预训练词向量将随训练微调")
    
    best_val_acc = 0.0
    
    for epoch in range(num_epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0
        train_preds = []
        train_labels = []
        
        for batch in train_loader:
            text = batch['text'].to(device)
            labels = batch['label'].to(device)
            
            optimizer.zero_grad()
            
            # 前向传播
            outputs = model(text)
            loss = criterion(outputs, labels)
            
            # 反向传播和优化
            loss.backward()
            optimizer.step()
            
            # 记录损失和预测结果
            train_loss += loss.item() * text.size(0)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            train_preds.extend(preds)
            train_labels.extend(labels.cpu().numpy())
        
        # 计算训练集指标
        train_loss = train_loss / len(train_loader.dataset)
        train_acc = accuracy_score_custom(train_labels, train_preds)
        
        # 验证阶段
        model.eval()
        val_loss = 0.0
        val_preds = []
        val_labels = []
        
        with torch.no_grad():
            for batch in val_loader:
                text = batch['text'].to(device)
                labels = batch['label'].to(device)
                
                outputs = model(text)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item() * text.size(0)
                preds = torch.argmax(outputs, dim=1).cpu().numpy()
                val_preds.extend(preds)
                val_labels.extend(labels.cpu().numpy())
        
        # 计算验证集指标
        val_loss = val_loss / len(val_loader.dataset)
        val_acc = accuracy_score_custom(val_labels, val_preds)
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'numlay_2_epoches_20_lr0.005_vocab_train_best_bilstm_model.pt')
            print(f"第 {epoch+1} 轮保存最佳模型，验证准确率: {val_acc:.4f}")
        
        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"训练损失: {train_loss:.4f}, 训练准确率: {train_acc:.4f}")
        print(f"验证损失: {val_loss:.4f}, 验证准确率: {val_acc:.4f}")
        print("-" * 50)
    
    return model

def main():
    # 配置参数
    VOCAB_PATH = "vocab_train.txt"  # 已生成的vocab文件路径
    WORD2VEC_PATH = "word2vec_vectors.txt"  # 预训练Word2Vec词向量文件路径
    TRAIN_PATH = "./SST-2/train.tsv"  # 训练集TSV文件
    DEV_PATH = "./SST-2/dev.tsv"      # 验证集TSV文件
    TEXT_COL = "sentence"     # 文本列名
    LABEL_COL = "label"       # 标签列名
    EMBEDDING_DIM = 50        # 必须与预训练Word2Vec的维度一致！
    HIDDEN_DIM = 256
    OUTPUT_DIM = 2            # 分类数量（SST-2为二分类）
    N_LAYERS = 2
    BIDIRECTIONAL = True  
    DROPOUT = 0.5
    MAX_LEN = 100             # 文本最大长度
    BATCH_SIZE = 32
    LEARNING_RATE = 0.005
    NUM_EPOCHS = 20
    FREEZE_EMBEDDING = False  # 是否冻结嵌入层
    
    # 加载设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 1. 加载词汇表
    vocab = Vocabulary(VOCAB_PATH)
    pad_idx = vocab.word_to_index(vocab.PAD_TOKEN)
    
    # 2. 加载预训练Word2Vec词向量
    print(f"\n开始加载预训练词向量: {WORD2VEC_PATH}")
    pretrained_embeds = load_pretrained_word2vec(
        vec_path=WORD2VEC_PATH,
        vocab=vocab,
        embedding_dim=EMBEDDING_DIM
    )
    
    # 3. 加载训练集和验证集
    train_texts, train_labels = load_tsv_data(TRAIN_PATH, TEXT_COL, LABEL_COL)
    dev_texts, dev_labels = load_tsv_data(DEV_PATH, TEXT_COL, LABEL_COL)
    
    # 创建数据集和数据加载器
    train_dataset = TextDataset(train_texts, train_labels, vocab, MAX_LEN)
    dev_dataset = TextDataset(dev_texts, dev_labels, vocab, MAX_LEN)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    dev_loader = DataLoader(dev_dataset, batch_size=BATCH_SIZE)
    
    # 4. 初始化模型（传入vocab和预训练嵌入矩阵）
    model = BiLSTMClassifier(
        vocab=vocab,  # 关键：传入vocab参数
        vocab_size=vocab.vocab_size,
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
        output_dim=OUTPUT_DIM,
        n_layers=N_LAYERS,
        bidirectional=BIDIRECTIONAL,
        dropout=DROPOUT,
        pad_idx=pad_idx,
        pretrained_embeds=pretrained_embeds
    ).to(device)
    
    # 5. 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # 6. 训练模型
    print("开始训练模型...")
    train_model(model, train_loader, dev_loader, criterion, optimizer, device, NUM_EPOCHS, FREEZE_EMBEDDING)
    
    # 7. 加载最佳模型并测试
    model.load_state_dict(torch.load('numlay_2_epoches_20_lr0.005_vocab_train_best_bilstm_model.pt'))
    model.eval()
    
    test_sentences = [
        "This is a wonderful movie",
        "I hate this film"
    ]
    
    print("\n测试预测结果:")
    with torch.no_grad():
        for sentence in test_sentences:
            tokens = sentence.lower().split()
            indices = [vocab.word_to_index(token) for token in tokens]
            if len(indices) < MAX_LEN:
                indices += [pad_idx] * (MAX_LEN - len(indices))
            else:
                indices = indices[:MAX_LEN]
            
            text_tensor = torch.tensor(indices, dtype=torch.long).unsqueeze(0).to(device)
            output = model(text_tensor)
            pred = torch.argmax(output, dim=1).item()
            print(f"句子: {sentence}")
            print(f"预测标签: {pred} (0: 负面, 1: 正面)\n")

if __name__ == "__main__":
    main()
