# evaluate.py - Fixed for Windows

import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np

# CONFIG
IMG_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 0  # 🔥 Set ke 0 untuk Windows

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using:", device)

def main():
    # TRANSFORM
    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # LOAD DATA
    val_data = datasets.ImageFolder("val", transform=val_transform)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    print(f"\n📂 Classes: {val_data.classes}")
    print(f"   Total validation samples: {len(val_data)}")

    # LOAD MODEL
    model = models.mobilenet_v2(weights=None)

    # Classifier sesuai dengan jumlah kelas
    model.classifier = nn.Sequential(
        nn.Dropout(0.6),
        nn.Linear(model.last_channel, 512),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(512, len(val_data.classes))
    )

    # Load checkpoint
    checkpoint = torch.load("model_best.pth", map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✅ Loaded model from epoch {checkpoint.get('epoch', 'unknown')}")
    else:
        model.load_state_dict(checkpoint)
        print("✅ Loaded model (legacy format)")

    model = model.to(device)
    model.eval()

    # EVALUATION
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    # ACCURACY
    acc = accuracy_score(all_labels, all_preds)
    print(f"\n📊 Overall Accuracy: {acc:.4f} ({acc*100:.2f}%)")

    # CLASSIFICATION REPORT
    print("\n📋 Classification Report:")
    print("="*60)
    print(classification_report(all_labels, all_preds, target_names=val_data.classes))

    # Per-class accuracy
    print("\n📈 Per-class Accuracy:")
    for i, class_name in enumerate(val_data.classes):
        class_mask = np.array(all_labels) == i
        if np.sum(class_mask) > 0:
            class_acc = np.sum(np.array(all_preds)[class_mask] == i) / np.sum(class_mask)
            print(f"   {class_name}: {class_acc:.4f} ({class_acc*100:.2f}%)")
        else:
            print(f"   {class_name}: No samples")

    # Confusion Matrix
    print("\n📊 Confusion Matrix:")
    cm = confusion_matrix(all_labels, all_preds)
    print(cm)

    # Analisis kesalahan
    print("\n🔍 Error Analysis:")
    errors = []
    for i, (true, pred, probs) in enumerate(zip(all_labels, all_preds, all_probs)):
        if true != pred:
            errors.append({
                'true': val_data.classes[true],
                'pred': val_data.classes[pred],
                'confidence': max(probs)
            })

    print(f"   Total errors: {len(errors)}/{len(all_labels)} ({len(errors)/len(all_labels)*100:.2f}%)")
    if errors:
        error_counts = {}
        for e in errors:
            key = f"{e['true']} -> {e['pred']}"
            error_counts[key] = error_counts.get(key, 0) + 1
        print("   Most common errors:")
        for key, count in sorted(error_counts.items(), key=lambda x: x[1], reverse=True)[:5]:
            print(f"      {key}: {count} times")

if __name__ == '__main__':
    main()