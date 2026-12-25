# train.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import RoadSegDataset
from models import UNetPP
from tqdm import tqdm

DATA_DIR = "/Users/akshitgupta/Desktop/datathon/data"
EPOCHS = 20
BATCH_SIZE = 4
LR = 1e-4
PATCH_SIZE = 512

# -----------------------------
# Dice Loss
# -----------------------------
def dice_loss(pred, target, eps=1e-7):
    """Dice loss for binary segmentation"""
    pred = torch.sigmoid(pred)
    intersection = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = (2 * intersection + eps) / (union + eps)
    return 1 - dice.mean()

# -----------------------------
# Metrics
# -----------------------------
def iou_score(pred, target, threshold=0.5, eps=1e-7):
    pred = (torch.sigmoid(pred) > threshold).float()
    intersection = (pred * target).sum(dim=(1, 2, 3))
    union = (pred + target - pred * target).sum(dim=(1, 2, 3))
    return ((intersection + eps) / (union + eps)).mean().item()

def dice_score(pred, target, threshold=0.5, eps=1e-7):
    pred = (torch.sigmoid(pred) > threshold).float()
    intersection = (pred * target).sum(dim=(1, 2, 3))
    return (2 * intersection / (pred.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3)) + eps)).mean().item()

# -----------------------------
# Training function
# -----------------------------
def train():
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print("Using device:", device)

    # Dataset (uses every valid image/mask pair in DATA_DIR)
    dataset = RoadSegDataset(DATA_DIR, patch_size=PATCH_SIZE, is_train=True)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)

    # Model
    model = UNetPP(n_classes=1).to(device)

    # Loss + Optimizer
    bce_loss = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        total_iou = 0.0
        total_dice = 0.0

        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for imgs, masks, _ in pbar:
            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            logits = model(imgs)

            loss = bce_loss(logits, masks) + dice_loss(logits, masks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix({"loss": loss.item()})

            # Metrics, averaged over the whole epoch
            with torch.no_grad():
                total_iou += iou_score(logits, masks)
                total_dice += dice_score(logits, masks)

        print(f"Epoch {epoch+1}: Loss={total_loss/len(loader):.4f}  Dice={total_dice/len(loader):.4f}  IoU={total_iou/len(loader):.4f}")

    torch.save(model.state_dict(), "unetpp_best.pth")
    print("Model saved as unetpp_best.pth")


if __name__ == "__main__":
    train()
