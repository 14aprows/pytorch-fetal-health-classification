import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from sklearn.metrics import confusion_matrix

class Trainer:
    def __init__(self, model, train_loader, val_loader, lr=1e-3):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device)

        self.train_loader = train_loader
        self.val_loader = val_loader

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)

        self.best_acc = 0.0

    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0

        loop = tqdm(self.train_loader, desc=f"Epoch {epoch} [TRAIN]")
        for x, y in loop:
            x, y = x.to(self.device), y.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(x)
            loss = self.criterion(outputs, y)

            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        return total_loss / len(self.train_loader)
    
    def validate_epoch(self, epoch):
        self.model.eval()
        total_loss = 0
        preds_all, labels_all = [], []

        loop = tqdm(self.val_loader, desc=f"Epoch {epoch} [VALIDATION]")
        with torch.no_grad():
            for x, y in loop:
                x, y = x.to(self.device), y.to(self.device)

                out = self.model(x)
                loss = self.criterion(out, y)

                preds = torch.argmax(out, dim=1)

                total_loss += loss.item()
                preds_all.extend(preds.cpu().numpy())
                labels_all.extend(y.cpu().numpy())
        
        acc = (torch.tensor(preds_all) == torch.tensor(labels_all)).float().mean().item() * 100
        cm = confusion_matrix(labels_all, preds_all)

        return total_loss / len(self.val_loader), acc, cm
    
    def fit(self, epochs=50):
        for epoch in range(1, epochs + 1):
            train_loss = self.train_epoch(epoch)
            val_loss, val_acc, cm = self.validate_epoch(epoch)

            print(
                f"Epoch {epoch} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_acc:.2f}%"
            )
            print("Confusion Matrix:\n", cm)

            if val_acc > self.best_acc:
                self.best_acc = val_acc
                torch.save(self.model.state_dict(), "best_model.pth")
                print("Best model saved")