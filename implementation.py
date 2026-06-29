import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizer, BertForSequenceClassification
import numpy as np

class FakeNewsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]

        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            return_token_type_ids=False,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)
        }

class FakeNewsDetector:
    def __init__(self, model_name='bert-base-uncased', num_labels=2, max_len=128, batch_size=16, lr=2e-5):
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)
        self.max_len = max_len
        self.batch_size = batch_size
        self.lr = lr
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

    def train(self, train_texts, train_labels, val_texts, val_labels, epochs=3):
        train_dataset = FakeNewsDataset(train_texts, train_labels, self.tokenizer, self.max_len)
        val_dataset = FakeNewsDataset(val_texts, val_labels, self.tokenizer, self.max_len)

        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr)
        loss_fn = nn.CrossEntropyLoss()

        for epoch in range(epochs):
            self.model.train()
            total_train_loss = 0

            for batch in train_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['label'].to(self.device)

                optimizer.zero_grad()
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss
                total_train_loss += loss.item()
                loss.backward()
                optimizer.step()

            avg_train_loss = total_train_loss / len(train_loader)

            self.model.eval()
            total_val_loss = 0
            correct_predictions = 0

            with torch.no_grad():
                for batch in val_loader:
                    input_ids = batch['input_ids'].to(self.device)
                    attention_mask = batch['attention_mask'].to(self.device)
                    labels = batch['label'].to(self.device)

                    outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    loss = outputs.loss
                    total_val_loss += loss.item()

                    _, preds = torch.max(outputs.logits, dim=1)
                    correct_predictions += torch.sum(preds == labels)

            avg_val_loss = total_val_loss / len(val_loader)
            accuracy = correct_predictions.double() / len(val_dataset)

            print(f"Epoch {epoch + 1}/{epochs}")
            print(f"Train Loss: {avg_train_loss:.4f}")
            print(f"Validation Loss: {avg_val_loss:.4f}")
            print(f"Validation Accuracy: {accuracy:.4f}")

    def predict(self, texts):
        self.model.eval()
        dataset = FakeNewsDataset(texts, [0] * len(texts), self.tokenizer, self.max_len)
        loader = DataLoader(dataset, batch_size=self.batch_size)

        predictions = []

        with torch.no_grad():
            for batch in loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)

                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                _, preds = torch.max(outputs.logits, dim=1)
                predictions.extend(preds.cpu().numpy())

        return np.array(predictions)

if __name__ == '__main__':
    # Dummy data
    train_texts = ["This is a fake news article.", "This is a real news article."]
    train_labels = [0, 1]
    val_texts = ["Fake news example.", "Real news example."]
    val_labels = [0, 1]
    test_texts = ["This is another fake news.", "This is another real news."]

    detector = FakeNewsDetector()
    detector.train(train_texts, train_labels, val_texts, val_labels, epochs=2)
    predictions = detector.predict(test_texts)

    print("Predictions:", predictions)