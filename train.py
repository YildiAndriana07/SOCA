# train.py - Fixed for Windows multiprocessing

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, WeightedRandomSampler
from collections import Counter
import os

# CONFIG
BATCH_SIZE = 32
EPOCHS = 50
IMG_SIZE = 224
LEARNING_RATE = 0.0003
NUM_WORKERS = 0  # 🔥 Set ke 0 untuk Windows (hindari multiprocessing error)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using:", device)

    # =========================
    # TRANSFORM dengan augmentasi lebih agresif
    # =========================
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(30),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # =========================
    # LOAD DATA
    # =========================
    train_data = datasets.ImageFolder("train", transform=train_transform)
    val_data = datasets.ImageFolder("val", transform=val_transform)

    print(f"\n📂 Classes: {train_data.classes}")
    print(f"   Total classes: {len(train_data.classes)}")
    print(f"   Train samples: {len(train_data)}")
    print(f"   Val samples: {len(val_data)}")

    # =========================
    # WEIGHTED SAMPLER untuk handle class imbalance
    # =========================
    labels = [label for _, label in train_data.samples]
    class_counts = Counter(labels)
    num_classes = len(train_data.classes)
    total_samples = len(train_data)

    class_weights = [total_samples / (class_counts[i] * num_classes) for i in range(num_classes)]
    sample_weights = [class_weights[label] for label in labels]

    sampler = WeightedRandomSampler(sample_weights, len(sample_weights))

    # 🔥 NUM_WORKERS = 0 untuk Windows
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, sampler=sampler, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    print(f"\n📊 Class weights:")
    for i, class_name in enumerate(train_data.classes):
        print(f"   {class_name}: {class_weights[i]:.3f}")

    # =========================
    # MODEL dengan Dropout lebih tinggi
    # =========================
    model = models.mobilenet_v2(weights="DEFAULT")

    # Freeze early layers
    for param in model.features[:10].parameters():
        param.requires_grad = False

    # Classifier dengan dropout lebih agresif
    model.classifier = nn.Sequential(
        nn.Dropout(0.6),
        nn.Linear(model.last_channel, 512),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(512, num_classes)
    )

    model = model.to(device)

    # =========================
    # LOSS + OPTIMIZER
    # =========================
    criterion = nn.CrossEntropyLoss(label_smoothing=0.15)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)

    # =========================
    # TRAINING LOOP
    # =========================
    best_acc = 0
    patience = 8
    counter = 0

    print("\n" + "="*50)
    print("🚀 START TRAINING")
    print("="*50)

    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        print("-" * 40)
        
        # TRAIN
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            if (batch_idx + 1) % 50 == 0:
                print(f"   Batch {batch_idx+1}/{len(train_loader)}, Loss: {loss.item():.4f}")
        
        train_acc = train_correct / train_total
        
        # VALIDATION
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_acc = val_correct / val_total
        
        print(f"\n📊 Results:")
        print(f"   Train Loss: {train_loss/len(train_loader):.4f}, Train Acc: {train_acc:.4f}")
        print(f"   Val Loss: {val_loss/len(val_loader):.4f}, Val Acc: {val_acc:.4f}")
        
        # Scheduler
        scheduler.step(val_acc)
        
        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'classes': train_data.classes,
                'val_acc': val_acc,
                'epoch': epoch
            }, "model_best.pth")
            print(f"   ✅ Model terbaik disimpan! (Acc: {val_acc:.4f})")
            counter = 0
        else:
            counter += 1
            print(f"   No improvement for {counter} epochs")
        
        if counter >= patience:
            print(f"\n⛔ Early stopping triggered!")
            break

    print("\n" + "="*50)
    print("✅ TRAINING COMPLETE!")
    print(f"   Best validation accuracy: {best_acc:.4f}")
    print("="*50)

if __name__ == '__main__':
    main()