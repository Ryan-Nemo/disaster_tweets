#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kaggle 灾难推文分类 - 完美兼容 Python 3.12 + 最新库
已修复所有报错，直接复制粘贴就能跑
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

from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from transformers import get_linear_schedule_with_warmup

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from tqdm.auto import tqdm

# ====================== 分类器主体 ======================
class DisasterTweetClassifier:
    def __init__(self, model_name="distilbert-base-uncased", max_length=128, batch_size=32, epochs=8, lr=3e-5):
        self.device = torch.device('cpu')
        print(f"使用设备: {self.device}")

        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.epochs = epochs
        self.lr = lr

        self.tokenizer = DistilBertTokenizerFast.from_pretrained(model_name)
        self.model = None

    def clean_text(self, text):
        if not isinstance(text, str):
            return ""
        text = text.lower()
        text = re.sub(r'http\S+', ' ', text)          # 去网址
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)      # 只保留字母和空格
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def load_data(self, train_path='train.csv', test_path='test.csv'):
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
        labels = torch.tensor(train_df['target'].values)

        # 划分训练/验证集
        train_ids, val_ids, train_mask, val_mask, train_labels, val_labels = train_test_split(
            input_ids, attention_mask, labels,
            test_size=0.2, random_state=42, stratify=labels
        )

        train_dataset = self.TweetDataset(train_ids, train_mask, train_labels)
        val_dataset   = self.TweetDataset(val_ids,   val_mask,   val_labels)

        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        val_loader   = DataLoader(val_dataset,   batch_size=self.batch_size, shuffle=False)

        return train_loader, val_loader

    def train(self, train_loader, val_loader):
        self.model = DistilBertForSequenceClassification.from_pretrained(
            self.model_name, num_labels=2
        ).to(self.device)

        optimizer = AdamW(self.model.parameters(), lr=self.lr)
        total_steps = len(train_loader) * self.epochs
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

        best_f1 = 0.0

        for epoch in range(self.epochs):
            print(f"\n=== Epoch {epoch + 1}/{self.epochs} ===")
            self.model.train()
            total_loss = 0
            all_preds, all_labels = [], []

            for batch in tqdm(train_loader, desc="Training"):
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

            train_acc = accuracy_score(all_labels, all_preds)
            train_f1  = f1_score(all_labels, all_preds)

            val_acc, val_f1 = self.evaluate(val_loader)

            print(f"Train Loss: {total_loss/len(train_loader):.4f} | Acc: {train_acc:.4f} | F1: {train_f1:.4f}")
            print(f"Val   Acc : {val_acc:.4f} | F1: {val_f1:.4f}")

            if val_f1 > best_f1:
                best_f1 = val_f1
                torch.save(self.model.state_dict(), "best_model.pt")
                print("Best model saved! (F1={:.4f})".format(best_f1))

    def evaluate(self, loader):
        self.model.eval()
        all_preds, all_labels = [], []

        with torch.no_grad():
            for batch in tqdm(loader, desc="Evaluating", leave=False):
                input_ids      = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels         = batch['labels'].to(self.device)

                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                preds = torch.argmax(outputs.logits, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        return accuracy_score(all_labels, all_preds), f1_score(all_labels, all_preds)

    def predict_test(self, test_df):
        encodings = self.tokenizer(
            test_df['text_clean'].tolist(),
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        dataset = self.TweetDataset(
            encodings['input_ids'],
            encodings['attention_mask']
        )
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

    classifier = DisasterTweetClassifier(
        max_length=128,
        batch_size=32,
        epochs=4,        # 4个epoch基本就够了
        lr=3e-5
    )

    train_df, test_df = classifier.load_data()

    train_loader, val_loader = classifier.prepare_dataloaders(train_df)

    classifier.train(train_loader, val_loader)

    # 加载最好的模型进行最终预测
    if os.path.exists("best_model.pt"):
        classifier.model.load_state_dict(torch.load("best_model.pt", map_location=classifier.device))
        print("已加载最佳模型进行测试集预测")

    predictions = classifier.predict_test(test_df)

    submission = pd.DataFrame({'id': test_df['id'], 'target': predictions})
    submission.to_csv('submission.csv', index=False)
    print("\nsubmission.csv 已生成！")