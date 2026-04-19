# split_data.py - Updated with "Tidak Terdeteksi" class

import os
import shutil
import random

source_dir = "dataset"
train_dir = "train"
val_dir = "val"

split_ratio = 0.8
random.seed(42)  # Untuk reproducibility

# Buat folder train dan val
for folder in [train_dir, val_dir]:
    if os.path.exists(folder):
        shutil.rmtree(folder)
    os.makedirs(folder)

# Dapatkan semua kelas
classes = [d for d in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, d))]
print(f"📂 Kelas ditemukan: {classes}")

for class_name in classes:
    class_path = os.path.join(source_dir, class_name)
    
    if not os.path.isdir(class_path):
        continue
    
    # Ambil semua file gambar
    images = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    
    if len(images) == 0:
        print(f"⚠️  Peringatan: Tidak ada gambar di folder {class_name}")
        continue
    
    random.shuffle(images)
    
    split_index = int(len(images) * split_ratio)
    
    train_images = images[:split_index]
    val_images = images[split_index:]
    
    # Buat folder class di train dan val
    os.makedirs(os.path.join(train_dir, class_name), exist_ok=True)
    os.makedirs(os.path.join(val_dir, class_name), exist_ok=True)
    
    # Copy train images
    for img in train_images:
        src = os.path.join(class_path, img)
        dst = os.path.join(train_dir, class_name, img)
        shutil.copy2(src, dst)
    
    # Copy val images
    for img in val_images:
        src = os.path.join(class_path, img)
        dst = os.path.join(val_dir, class_name, img)
        shutil.copy2(src, dst)
    
    print(f"✅ {class_name}: {len(train_images)} train, {len(val_images)} val")

print("\n" + "="*50)
print("📊 SPLIT COMPLETE!")
print(f"Train dir: {train_dir}")
print(f"Val dir: {val_dir}")

# Tampilkan statistik
print("\n📊 STATISTIK AKHIR:")
for class_name in os.listdir(train_dir):
    if os.path.isdir(os.path.join(train_dir, class_name)):
        train_count = len(os.listdir(os.path.join(train_dir, class_name)))
        val_count = len(os.listdir(os.path.join(val_dir, class_name))) if os.path.exists(os.path.join(val_dir, class_name)) else 0
        print(f"   {class_name}: train={train_count}, val={val_count}")