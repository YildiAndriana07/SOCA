"""
server.py - Ocularis AI Backend (DENGAN OLLAMA)
Fitur:
- Deteksi 7 penyakit mata + "Tidak Terdeteksi"
- Integrasi LLM (Ollama) untuk saran medis REAL-TIME
- CORS enabled untuk frontend
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import base64
import io
import requests
import os
import numpy as np
from datetime import datetime
import time

app = Flask(__name__)
CORS(app)

# =========================
# CONFIG
# =========================
IMG_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen2.5:3b"
OLLAMA_TIMEOUT = 30  # Timeout 30 detik untuk Ollama

# 8 Classes (termasuk Tidak Terdeteksi)
CLASS_NAMES = [
    'Bulging Eyes',
    'Cataract',
    'Crossed Eyes',
    'Dark Circles + Eyebags',
    'Eyelid',
    'Konjungtivitis',
    'Normal',
    'Tidak Terdeteksi'
]

# 🔥 CONFIDENCE THRESHOLD
MIN_CONFIDENCE_FOR_DISEASE = 0.45
MIN_CONFIDENCE_FOR_NORMAL = 0.35

# Deskripsi untuk setiap kondisi (untuk fallback jika Ollama error)
CONDITION_DESCRIPTIONS = {
    'Bulging Eyes': 'Mata menonjol (proptosis) bisa disebabkan oleh gangguan tiroid atau kondisi lain.',
    'Cataract': 'Katarak adalah kekeruhan pada lensa mata yang menyebabkan penglihatan kabur.',
    'Crossed Eyes': 'Mata juling (strabismus) adalah kondisi dimana kedua mata tidak sejajar.',
    'Dark Circles + Eyebags': 'Lingkaran hitam dan kantung mata bisa disebabkan oleh kurang tidur, alergi, atau kelelahan.',
    'Eyelid': 'Gangguan pada kelopak mata seperti bintitan (hordeolum) atau peradangan kelopak (blefaritis).',
    'Konjungtivitis': 'Konjungtivitis atau mata merah adalah peradangan pada selaput konjungtiva akibat infeksi atau alergi.',
    'Normal': 'Mata dalam kondisi sehat tanpa tanda-tanda gangguan yang signifikan.',
    'Tidak Terdeteksi': 'Gambar tidak dikenali sebagai area mata. Pastikan foto menunjukkan area mata dengan jelas dan pencahayaan cukup.'
}

# =========================
# LOAD MODEL
# =========================
def load_model():
    """Load model yang sudah ditraining dengan 8 kelas"""
    model_path = "model_best.pth"

    if not os.path.exists(model_path):
        print(f"⚠️ Model {model_path} tidak ditemukan!")
        return None, CLASS_NAMES

    try:
        checkpoint = torch.load(model_path, map_location=DEVICE)
        
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
            saved_classes = checkpoint.get('classes', CLASS_NAMES)
            print(f"   Loaded from epoch {checkpoint.get('epoch', 'unknown')}")
        else:
            state_dict = checkpoint
            saved_classes = CLASS_NAMES
        
        print(f"   Classes from checkpoint: {saved_classes}")
        
        model = models.mobilenet_v2(weights=None)
        model.classifier = nn.Sequential(
            nn.Dropout(0.6),
            nn.Linear(model.last_channel, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, len(saved_classes))
        )
        
        model.load_state_dict(state_dict)
        model = model.to(DEVICE)
        model.eval()
        
        print(f"✅ Model loaded! Device: {DEVICE}")
        return model, saved_classes
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None, CLASS_NAMES

model, loaded_classes = load_model()
CLASS_NAMES = loaded_classes

# =========================
# TRANSFORM
# =========================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# =========================
# FUNGSI OLLAMA
# =========================

def check_ollama_status():
    """Cek apakah Ollama berjalan"""
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=3)
        return response.status_code == 200
    except:
        return False

def generate_advice_with_ollama(predicted_class, confidence):
    """
    Generate saran medis menggunakan Ollama (real-time)
    Returns: (advice_text, from_ollama)
    """
    # Cek Ollama status
    if not check_ollama_status():
        print("⚠️ Ollama tidak berjalan, menggunakan fallback")
        return generate_fallback_advice(predicted_class, confidence), False
    
    # Handle special cases
    if predicted_class == 'Tidak Terdeteksi':
        return generate_fallback_advice(predicted_class, confidence), False
    
    if predicted_class == 'Normal':
        return generate_fallback_advice(predicted_class, confidence), False
    
    # Prompt untuk Ollama
    prompt = f"""Anda adalah asisten kesehatan mata profesional. Berikan saran medis untuk kondisi berikut:

KONDISI YANG TERDETEKSI: {predicted_class}
TINGKAT KEYAKINAN: {confidence*100:.1f}%

INSTRUKSI PENTING:
- Fokus pada kondisi {predicted_class} SAJA
- Jangan berikan saran untuk kondisi lain

FORMAT RESPON (gunakan bahasa Indonesia yang ramah):

**Penjelasan Singkat:**
(1-2 kalimat tentang {predicted_class})

**Gejala yang Umum:**
• Gejala 1
• Gejala 2
• Gejala 3

**Saran Perawatan di Rumah:**
• Saran 1
• Saran 2
• Saran 3
• Saran 4

**Kapan Harus ke Dokter:**
(Tanda-tanda yang memerlukan konsultasi medis)

⚠️ *Hasil deteksi ini bersifat awal. Konsultasi ke dokter mata untuk diagnosis pasti.*

Batasi respons maksimal 200 kata. Gunakan **tebal** untuk subjudul."""
    
    try:
        print(f"🤖 Memanggil Ollama untuk {predicted_class}...")
        start_time = time.time()
        
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.5,
                    "num_predict": 500,
                    "top_k": 40,
                    "top_p": 0.9
                }
            },
            timeout=OLLAMA_TIMEOUT
        )
        
        elapsed = time.time() - start_time
        print(f"   Ollama response time: {elapsed:.2f} seconds")
        
        if response.status_code == 200:
            result = response.json()
            advice = result.get("response", "").strip()
            if advice and len(advice) > 50:
                print(f"   ✅ Ollama berhasil generate saran ({len(advice)} chars)")
                return advice, True
            else:
                print(f"   ⚠️ Respons Ollama terlalu pendek, gunakan fallback")
                return generate_fallback_advice(predicted_class, confidence), False
        else:
            print(f"   ❌ Ollama error: {response.status_code}")
            return generate_fallback_advice(predicted_class, confidence), False
            
    except requests.exceptions.Timeout:
        print(f"   ❌ Ollama timeout setelah {OLLAMA_TIMEOUT} detik")
        return generate_fallback_advice(predicted_class, confidence), False
    except Exception as e:
        print(f"   ❌ Ollama exception: {e}")
        return generate_fallback_advice(predicted_class, confidence), False

def generate_fallback_advice(predicted_class, confidence):
    """Fallback advice (hardcode) jika Ollama error"""
    desc = CONDITION_DESCRIPTIONS.get(predicted_class, "Kondisi mata yang perlu diperhatikan.")
    
    if predicted_class == 'Tidak Terdeteksi':
        return f"""⚠️ **Gambar Tidak Dikenali**

**Penjelasan:**
Sistem tidak dapat mendeteksi area mata pada gambar yang Anda upload.

**Tips untuk hasil yang lebih baik:**
• Pastikan foto menunjukkan area mata dengan jelas
• Hadapkan wajah lurus ke kamera
• Pastikan pencahayaan cukup (tidak terlalu gelap/terang)
• Jaga jarak kamera 30-40 cm dari wajah
• Hindari gambar blur atau gerakan saat memotret

Silakan coba lagi dengan foto yang lebih jelas."""

    elif predicted_class == 'Normal':
        return f"""✅ **Mata Anda terlihat normal!** (Keyakinan: {confidence*100:.1f}%)

**Penjelasan:**
Mata Anda dalam kondisi sehat tanpa tanda-tanda kelainan yang signifikan.

**Tips menjaga kesehatan mata:**
• Terapkan aturan 20-20-20 (setiap 20 menit, lihat 20 kaki selama 20 detik)
• Konsumsi makanan kaya vitamin A (wortel, bayam, ubi)
• Gunakan kacamata anti radiasi saat di depan layar
• Istirahat cukup 7-8 jam per hari
• Periksakan mata rutin setiap 6-12 bulan

⚠️ *Deteksi ini bersifat awal. Konsultasi ke dokter mata untuk pemeriksaan lebih lanjut.*"""

    else:
        return f"""🔍 **Hasil Deteksi: {predicted_class}** (Keyakinan: {confidence*100:.1f}%)

{desc}

💡 **Saran Umum:**
• Konsultasikan dengan dokter mata untuk diagnosis pasti
• Hindari menggosok mata
• Jaga kebersihan area mata
• Istirahatkan mata secara teratur

⚠️ *Hasil deteksi ini bersifat awal. Konsultasi ke dokter mata untuk diagnosis dan pengobatan yang tepat.*"""

# =========================
# FUNGSI BANTU LAIN
# =========================

def check_brightness(image):
    """Cek kecerahan gambar - hanya peringatan"""
    try:
        gray = image.convert('L')
        img_array = np.array(gray, dtype=np.float32)
        brightness = float(np.mean(img_array))
        
        if brightness < 30:
            return False, f"Gambar sangat gelap (kecerahan: {brightness:.0f})"
        elif brightness < 50:
            return True, f"Pencahayaan kurang optimal (kecerahan: {brightness:.0f})"
        return True, None
    except:
        return True, None

# =========================
# HEALTH CHECK
# =========================
@app.route('/health', methods=['GET'])
def health():
    ollama_status = check_ollama_status()
    return jsonify({
        "status": "ok",
        "device": str(DEVICE),
        "model_loaded": model is not None,
        "ollama_running": ollama_status,
        "classes": CLASS_NAMES,
        "num_classes": len(CLASS_NAMES),
        "timestamp": datetime.now().isoformat()
    })

# =========================
# PREDICT ENDPOINT
# =========================
@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({"error": "Model tidak tersedia"}), 500
    
    try:
        data = request.json
        if not data or 'image' not in data:
            return jsonify({"error": "No image provided"}), 400
        
        image_base64 = data['image']
        image_bytes = base64.b64decode(image_base64)
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        # Cek kecerahan (hanya peringatan)
        is_bright_enough, brightness_warning = check_brightness(image)
        
        # Transform
        image_tensor = transform(image).unsqueeze(0).to(DEVICE)
        
        # Predict
        with torch.no_grad():
            outputs = model(image_tensor)
            probs = torch.softmax(outputs, dim=1)[0]
        
        # Format hasil
        results = []
        for i, p in enumerate(probs):
            results.append({
                "class": CLASS_NAMES[i],
                "confidence": float(p)
            })
        
        results = sorted(results, key=lambda x: x['confidence'], reverse=True)
        
        top_pred = results[0]
        top_conf = top_pred['confidence']
        
        # 🔥 FILTER BERDASARKAN CONFIDENCE
        if top_conf < 0.30:
            advice, from_ollama = generate_advice_with_ollama('Tidak Terdeteksi', 0)
            return jsonify({
                "success": True,
                "predictions": [{"class": "Tidak Terdeteksi", "confidence": 0.95}] + results[:3],
                "advice": advice,
                "from_ollama": from_ollama,
                "warning": f"Keyakinan deteksi rendah ({top_conf*100:.1f}%)",
                "timestamp": datetime.now().isoformat()
            })
        
        if top_pred['class'] != 'Tidak Terdeteksi' and top_pred['class'] != 'Normal':
            if top_conf < MIN_CONFIDENCE_FOR_DISEASE:
                advice, from_ollama = generate_advice_with_ollama('Tidak Terdeteksi', 0)
                return jsonify({
                    "success": True,
                    "predictions": [{"class": "Tidak Terdeteksi", "confidence": 0.90}] + results[:3],
                    "advice": advice,
                    "from_ollama": from_ollama,
                    "warning": f"Keyakinan deteksi rendah ({top_conf*100:.1f}%)",
                    "timestamp": datetime.now().isoformat()
                })
        
        # 🔥 GENERATE SARAN DENGAN OLLAMA (REAL-TIME)
        advice, from_ollama = generate_advice_with_ollama(top_pred['class'], top_conf)
        
        response_data = {
            "success": True,
            "predictions": results,
            "advice": advice,
            "from_ollama": from_ollama,
            "timestamp": datetime.now().isoformat()
        }
        
        if brightness_warning:
            response_data["warning"] = brightness_warning
        
        return jsonify(response_data)
        
    except Exception as e:
        print(f"Error in predict: {str(e)}")
        return jsonify({"error": str(e), "success": False}), 500

# =========================
# RUN SERVER
# =========================
if __name__ == '__main__':
    print("\n" + "="*50)
    print("🚀 OCULARIS AI SERVER (WITH OLLAMA)")
    print("="*50)
    print(f"Device: {DEVICE}")
    print(f"Model loaded: {'✅' if model else '❌'}")
    print(f"Classes: {CLASS_NAMES}")
    print(f"\n🔒 CONFIDENCE THRESHOLD:")
    print(f"   Min confidence for disease: {MIN_CONFIDENCE_FOR_DISEASE*100}%")
    print(f"   Min confidence for normal: {MIN_CONFIDENCE_FOR_NORMAL*100}%")
    print(f"   Absolute min: 30%")
    
    ollama_ok = check_ollama_status()
    print(f"\n🤖 OLLAMA STATUS: {'✅ RUNNING' if ollama_ok else '❌ NOT RUNNING'}")
    if ollama_ok:
        print(f"   Model: {OLLAMA_MODEL}")
        print(f"   Timeout: {OLLAMA_TIMEOUT}s")
    else:
        print(f"   Jalankan: ollama run {OLLAMA_MODEL}")
    
    print("="*50)
    print("Server running at: http://localhost:5000")
    print("Health check: http://localhost:5000/health")
    print("="*50 + "\n")
    
    app.run(debug=True, port=5000, host='0.0.0.0')