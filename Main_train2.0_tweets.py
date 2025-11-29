"""
Kaggle 灾难推文分类 - 增强可视化版
已集成训练过程实时图表 + 混淆矩阵 + 自动保存
直接运行即可生成 training_plots_tweets/ 文件夹和所有高清图表
"""

import os
import re
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.nn.utils import clip_grad_norm_

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import get_linear_schedule_with_warmup

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.auto import tqdm

plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# ====================== 分类器主体 ======================
class DisasterTweetClassifier:
    def __init__(self, model_name="roberta-base", max_length=128, batch_size=32, epochs=6, lr=2e-5):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {self.device}")

        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.epochs = epochs
        self.lr = lr

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = None

        # 创建图表保存目录
        os.makedirs("training_plots_tweets", exist_ok=True)

    def clean_text(self, text):
        if not isinstance(text, str):
            return ""
        text = text.lower()
        text = re.sub(r'http\S+', ' ', text)
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def load_data(self, train_path='tweets.csv', test_path='test.csv'):
        print("正在加载数据...")
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)

        print(f"训练集: {train_df.shape} | 测试集: {test_df.shape}")
        print(f"标签分布:\n{train_df['target'].value_counts()}")

        train_df['text_clean'] = train_df['text'].apply(self.clean_text)
        test_df['text_clean'] = test_df['text'].apply(self.clean_text)

        return train_df, test_df

    class TweetDataset(Dataset):
        def __init__(self, input_ids, attention_mask, labels=None):
            self.input_ids = input_ids
            self.attention_mask = attention_mask
            self.labels = labels

        def __len__(self):
            return len(self.input_ids)

        def __getitem__(self, idx):
            item = {
                'input_ids': self.input_ids[idx],
                'attention_mask': self.attention_mask[idx]
            }
            if self.labels is not None:
                item['labels'] = self.labels[idx]
            return item

    def prepare_dataloaders(self, train_df):
        encodings = self.tokenizer(
            train_df['text_clean'].tolist(),
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        input_ids = encodings['input_ids']
        attention_mask = encodings['attention_mask']
        labels = torch.tensor(train_df['target'].values, dtype=torch.long)

        train_ids, val_ids, train_mask, val_mask, train_labels, val_labels = train_test_split(
            input_ids, attention_mask, labels,
            test_size=0.2, random_state=42, stratify=labels
        )

        train_dataset = self.TweetDataset(train_ids, train_mask, train_labels)
        val_dataset   = self.TweetDataset(val_ids,   val_mask,   val_labels)

        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        val_loader   = DataLoader(val_dataset,   batch_size=self.batch_size, shuffle=False)

        return train_loader, val_loader

    # ==================== 关键：新版 train() + 可视化 ====================
    def train(self, train_loader, val_loader):
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, num_labels=2
        ).to(self.device)

        optimizer = AdamW(self.model.parameters(), lr=self.lr)
        total_steps = len(train_loader) * self.epochs
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

        history = {
            'train_loss': [], 'train_acc': [], 'train_f1': [],
            'val_loss': [], 'val_acc': [], 'val_f1': [], 'lr': []
        }
        best_f1 = 0.0

        print(f"开始训练 {self.epochs} 个 epoch...")
        for epoch in range(self.epochs):
            print(f"\n{'='*20} Epoch {epoch + 1}/{self.epochs} {'='*20}")

            # ---------- 训练 ----------
            self.model.train()
            total_loss = 0
            all_preds, all_labels = [], []

            progress_bar = tqdm(train_loader, desc=f"Training Epoch {epoch+1}")

            for batch in progress_bar:
                input_ids      = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels         = batch['labels'].to(self.device)

                outputs = self.model(input_ids=input_ids,
                                     attention_mask=attention_mask,
                                     labels=labels)
                loss = outputs.loss
                loss.backward()

                total_loss += loss.item()
                clip_grad_norm_(self.model.parameters(), 1.0)

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                preds = torch.argmax(outputs.logits, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

                current_lr = optimizer.param_groups[0]['lr']
                progress_bar.set_postfix({'loss': f'{loss.item():.4f}', 'lr': f'{current_lr:.2e}'})

            # ---------- 记录训练指标 ----------
            avg_train_loss = total_loss / len(train_loader)
            train_acc = accuracy_score(all_labels, all_preds)
            train_f1  = f1_score(all_labels, all_preds)

            # ---------- 验证 ----------
            val_loss, val_acc, val_f1, val_preds, val_true = self.evaluate_with_loss(val_loader)

            # ---------- 保存历史 ----------
            history['train_loss'].append(avg_train_loss)
            history['train_acc'].append(train_acc)
            history['train_f1'].append(train_f1)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)
            history['val_f1'].append(val_f1)
            history['lr'].append(current_lr)

            print(f"Train → Loss: {avg_train_loss:.4f} | Acc: {train_acc:.4f} | F1: {train_f1:.4f}")
            print(f"Val   → Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | F1: {val_f1:.4f}")

            # ---------- 保存最佳模型 ----------
            if val_f1 > best_f1:
                best_f1 = val_f1
                torch.save(self.model.state_dict(), "best_model_tweets.pt")
                print(f"Best model saved! Val F1 = {best_f1:.5f}")

            # ---------- 实时绘图 ----------
            self.plot_training_history(history, epoch + 1)
            if epoch == self.epochs - 1:
                self.plot_confusion_matrix(val_true, val_preds)

        print(f"\n训练完成！最高验证 F1: {best_f1:.5f}")
        return history

    def evaluate_with_loss(self, loader):
        self.model.eval()
        total_loss = 0
        all_preds, all_labels = [], []

        with torch.no_grad():
            for batch in tqdm(loader, desc="Evaluating", leave=False):
                input_ids      = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels         = batch['labels'].to(self.device)

                outputs = self.model(input_ids=input_ids,
                                     attention_mask=attention_mask,
                                     labels=labels)
                total_loss += outputs.loss.item()

                preds = torch.argmax(outputs.logits, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        avg_loss = total_loss / len(loader)
        acc = accuracy_score(all_labels, all_preds)
        f1  = f1_score(all_labels, all_preds)
        return avg_loss, acc, f1, all_preds, all_labels

    def plot_training_history(self, history, current_epoch):
        epochs = range(1, current_epoch + 1)
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

        # Loss
        ax1.plot(epochs, history['train_loss'], 'o-', label='Train Loss', linewidth=2.5)
        ax1.plot(epochs, history['val_loss'], 's-', label='Val Loss', linewidth=2.5)
        ax1.set_title('Loss Curve', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Loss')
        ax1.legend(); ax1.grid(True, alpha=0.3)

        # Accuracy
        ax2.plot(epochs, history['train_acc'], 'o-', label='Train Acc', linewidth=2.5)
        ax2.plot(epochs, history['val_acc'], 's-', label='Val Acc', linewidth=2.5)
        ax2.set_title('Accuracy Curve', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Accuracy')
        ax2.legend(); ax2.grid(True, alpha=0.3)

        # F1
        ax3.plot(epochs, history['train_f1'], 'o-', label='Train F1', linewidth=2.5)
        ax3.plot(epochs, history['val_f1'], 's-', label='Val F1', linewidth=2.5)
        ax3.set_title('F1 Score Curve', fontsize=14, fontweight='bold')
        ax3.set_ylabel('F1 Score')
        ax3.set_xlabel('Epoch')
        ax3.legend(); ax3.grid(True, alpha=0.3)

        # Learning Rate
        ax4.plot(epochs, history['lr'], 'D-', color='green', label='Learning Rate', markersize=8)
        ax4.set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        ax4.set_ylabel('LR')
        ax4.set_xlabel('Epoch')
        ax4.legend(); ax4.grid(True, alpha=0.3)

        plt.suptitle(f'Training Progress - Epoch {current_epoch}/{self.epochs}', fontsize=18, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f"training_plots_tweets/training_progress_epoch_{current_epoch}.png", dpi=300, bbox_inches='tight')
        plt.close()

    def plot_confusion_matrix(self, y_true, y_pred):
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(7, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Not Disaster', 'Real Disaster'],
                    yticklabels=['Not Disaster', 'Real Disaster'],
                    annot_kws={"size": 16})
        plt.title('Validation Set Confusion Matrix', fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=14)
        plt.xlabel('Predicted Label', fontsize=14)
        plt.savefig("training_plots_tweets/confusion_matrix.png", dpi=300, bbox_inches='tight')
        plt.close()

    def predict_test(self, test_df):
        encodings = self.tokenizer(
            test_df['text_clean'].tolist(),
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        dataset = self.TweetDataset(encodings['input_ids'], encodings['attention_mask'])
        loader = DataLoader(dataset, batch_size=self.batch_size)

        self.model.eval()
        predictions = []

        with torch.no_grad():
            for batch in tqdm(loader, desc="Predicting test"):
                input_ids      = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)

                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                pred = torch.argmax(outputs.logits, dim=1)
                predictions.extend(pred.cpu().numpy())

        return predictions


# ====================== 主程序 ======================
if __name__ == "__main__":
    if not os.path.exists('train.csv') or not os.path.exists('test.csv'):
        print("请确保 train.csv 和 test.csv 放在脚本同目录下！")
        exit(1)

    # 推荐配置：RoBERTa-base + 6 epoch + 小学习率 → 轻松 0.85+
    classifier = DisasterTweetClassifier(
        model_name="roberta-base",      # 改这里就能换模型
        max_length=128,
        batch_size=32,
        epochs=6,
        lr=2e-5
    )

    train_df, test_df = classifier.load_data()
    train_loader, val_loader = classifier.prepare_dataloaders(train_df)

    classifier.train(train_loader, val_loader)

    # 加载最佳模型进行预测
    if os.path.exists("best_model_tweets.pt"):
        classifier.model.load_state_dict(torch.load("best_model_tweets.pt", map_location=classifier.device))
        print("已加载最佳模型进行测试集预测")

    predictions = classifier.predict_test(test_df)

    submission = pd.DataFrame({'id': test_df['id'], 'target': predictions})
    submission.to_csv('submission.csv', index=False)
    print("\nsubmission.csv 已生成！")
    print("所有训练图表已保存至 training_plots/ 文件夹")