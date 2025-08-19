import torch
import torch.optim as optim
import torch.nn as nn
from model import HybridCNNTransformer
from data import SARDataset, UnlabeledSARDataset, transform
from utils import iou, f1_score, dice_score

def semi_supervised_train(model, labeled_loader, unlabeled_loader, epochs=50, lr=0.001):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    supervised_loss = nn.BCELoss()  # Binary cross-entropy for segmentation
    consistency_weight = 0.1  # Ramp up over epochs

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        # Supervised part
        for img, label in labeled_loader:
            optimizer.zero_grad()
            pred = model(img)
            loss = supervised_loss(pred, label.unsqueeze(1))  # Add channel dim
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        # Semi-supervised part (consistency regularization)
        for u_img in unlabeled_loader:
            optimizer.zero_grad()
            # Two augmentations for consistency
            aug1 = transform(u_img)
            aug2 = transform(u_img)
            pred1 = model(aug1)
            pred2 = model(aug2)
            # Pseudo-label from one, enforce consistency
            pseudo_label = (pred1 > 0.5).float()
            cons_loss = nn.MSELoss()(pred2, pseudo_label.detach()) * consistency_weight
            cons_loss.backward()
            optimizer.step()
            total_loss += cons_loss.item()
        
        # Evaluation (placeholder; use val set)
        print(f"Epoch {epoch}: Loss {total_loss / (len(labeled_loader) + len(unlabeled_loader))}")
        # Compute metrics on val set here: iou, f1, dice

# Example usage
# model = HybridCNNTransformer()
# labeled_loader = ...  # From data.py
# unlabeled_loader = ...
# semi_supervised_train(model, labeled_loader, unlabeled_loader)