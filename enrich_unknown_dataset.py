# enrich_unknown_dataset.py
# Tambahkan berbagai jenis gambar "bukan mata" ke kelas Tidak Terdeteksi

import os
import random
import requests
from PIL import Image, ImageDraw, ImageFont
import numpy as np

# Folder tujuan
unknown_dir = "dataset/Tidak Terdeteksi"
os.makedirs(unknown_dir, exist_ok=True)

print("📁 Memperkaya dataset 'Tidak Terdeteksi'...")
print("="*50)

# =========================================================
# 1. Generate gambar dengan teks (seperti diagram)
# =========================================================
def generate_text_image(text, size=(224, 224), save_path=None):
    """Generate gambar dengan teks"""
    img = Image.new('RGB', size, color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    
    # Font size sederhana
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        font = ImageFont.load_default()
    
    # Hitung posisi teks
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    x = (size[0] - text_width) // 2
    y = (size[1] - text_height) // 2
    
    draw.text((x, y), text, fill=(0, 0, 0), font=font)
    
    if save_path:
        img.save(save_path)
    return img

# =========================================================
# 2. Generate gambar diagram sederhana
# =========================================================
def generate_diagram(size=(224, 224), save_path=None):
    """Generate diagram sederhana (lingkaran, kotak, panah)"""
    img = Image.new('RGB', size, color=(240, 248, 255))
    draw = ImageDraw.Draw(img)
    
    # Gambar lingkaran
    draw.ellipse([50, 50, 174, 174], outline=(0, 100, 200), width=3)
    draw.ellipse([100, 100, 124, 124], fill=(0, 150, 255))
    
    # Gambar kotak
    draw.rectangle([20, 180, 80, 210], outline=(200, 100, 0), width=2)
    draw.rectangle([144, 180, 204, 210], outline=(200, 100, 0), width=2)
    
    # Gambar panah
    draw.line([80, 195, 144, 195], fill=(255, 0, 0), width=3)
    draw.polygon([144, 190, 154, 195, 144, 200], fill=(255, 0, 0))
    
    if save_path:
        img.save(save_path)
    return img

# =========================================================
# 3. Generate gambar landscape/pemandangan
# =========================================================
def generate_landscape(size=(224, 224), save_path=None):
    """Generate gambar landscape sederhana"""
    img = Image.new('RGB', size, color=(135, 206, 235))  # Langit biru
    
    # Matahari
    draw = ImageDraw.Draw(img)
    draw.ellipse([170, 20, 210, 60], fill=(255, 255, 0))
    
    # Tanah
    draw.rectangle([0, 150, 224, 224], fill=(34, 139, 34))
    
    # Pohon sederhana
    draw.rectangle([30, 100, 50, 180], fill=(139, 69, 19))
    draw.ellipse([10, 70, 70, 120], fill=(0, 100, 0))
    
    if save_path:
        img.save(save_path)
    return img

# =========================================================
# 4. Generate gambar abstract pattern
# =========================================================
def generate_abstract_pattern(size=(224, 224), save_path=None):
    """Generate abstract pattern"""
    img = Image.new('RGB', size, color=(20, 20, 40))
    draw = ImageDraw.Draw(img)
    
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
    
    for _ in range(50):
        x1 = random.randint(0, size[0])
        y1 = random.randint(0, size[1])
        x2 = random.randint(0, size[0])
        y2 = random.randint(0, size[1])
        color = random.choice(colors)
        draw.line([x1, y1, x2, y2], fill=color, width=random.randint(1, 5))
    
    if save_path:
        img.save(save_path)
    return img

# =========================================================
# 5. Generate gambar benda acak (lingkaran, kotak, segitiga)
# =========================================================
def generate_shapes(size=(224, 224), save_path=None):
    """Generate gambar dengan bentuk geometris"""
    img = Image.new('RGB', size, color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    
    # Lingkaran merah
    draw.ellipse([30, 30, 100, 100], fill=(255, 0, 0))
    
    # Kotak biru
    draw.rectangle([120, 30, 190, 100], fill=(0, 0, 255))
    
    # Segitiga hijau
    draw.polygon([(50, 150), (100, 200), (0, 200)], fill=(0, 255, 0))
    
    if save_path:
        img.save(save_path)
    return img

# =========================================================
# 6. Download gambar dari internet (opsional - hati2 hak cipta)
# =========================================================
def download_image(url, save_path):
    """Download image from URL"""
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            with open(save_path, 'wb') as f:
                f.write(response.content)
            return True
    except:
        pass
    return False

# =========================================================
# GENERATE SEMUA GAMBAR
# =========================================================

# Hitung jumlah gambar yang sudah ada
existing = len([f for f in os.listdir(unknown_dir) if f.endswith(('.jpg', '.png', '.jpeg'))])
print(f"Existing images: {existing}")

# Target total gambar
target = 1000
need = target - existing

if need > 0:
    print(f"Need to generate: {need} images")
    
    functions = [
        ("text_agile", lambda i: generate_text_image("AGILE", save_path=os.path.join(unknown_dir, f"text_agile_{i}.jpg"))),
        ("text_diagram", lambda i: generate_text_image("DIAGRAM", save_path=os.path.join(unknown_dir, f"text_diagram_{i}.jpg"))),
        ("text_flowchart", lambda i: generate_text_image("FLOWCHART", save_path=os.path.join(unknown_dir, f"text_flowchart_{i}.jpg"))),
        ("diagram", lambda i: generate_diagram(save_path=os.path.join(unknown_dir, f"diagram_{i}.jpg"))),
        ("landscape", lambda i: generate_landscape(save_path=os.path.join(unknown_dir, f"landscape_{i}.jpg"))),
        ("abstract", lambda i: generate_abstract_pattern(save_path=os.path.join(unknown_dir, f"abstract_{i}.jpg"))),
        ("shapes", lambda i: generate_shapes(save_path=os.path.join(unknown_dir, f"shapes_{i}.jpg"))),
    ]
    
    generated = 0
    for name, func in functions:
        for i in range(need // len(functions) + 1):
            if generated >= need:
                break
            try:
                func(i)
                generated += 1
                if generated % 50 == 0:
                    print(f"   Generated {generated}/{need} images")
            except Exception as e:
                print(f"   Error generating {name}: {e}")
    
    print(f"✅ Generated {generated} new images")
else:
    print("✅ Dataset already sufficient")

print("\n" + "="*50)
print("📊 FINAL STATISTICS:")
total = len([f for f in os.listdir(unknown_dir) if f.endswith(('.jpg', '.png', '.jpeg'))])
print(f"   'Tidak Terdeteksi' class: {total} images")
print("="*50)