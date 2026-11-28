import io
import base64
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DEVICE = torch.device("cpu")
IMG_SIZE = 224
THRESHOLD = 0.5
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

# Arsitektur identik dengan notebook
model = models.densenet121(weights=None)
model.classifier = nn.Sequential(
    nn.Dropout(0.2),
    nn.Linear(model.classifier.in_features, 2)
)
for m in model.modules():
    if isinstance(m, nn.ReLU):
        m.inplace = False

state_dict = torch.load("best_densenet121.pth", map_location=DEVICE)
model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()

cam = GradCAM(model=model, target_layers=[model.features.norm5])

@app.get("/")
def home():
    return {"status": "API Glaukoma Grad-CAM aktif"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    img = Image.open(io.BytesIO(contents)).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    
    rgb = np.asarray(img, dtype=np.float32) / 255.0
    x = eval_tf(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(x)
        prob_glaukoma = float(torch.softmax(logits, dim=1)[0, 1].item())

    is_glaukoma = prob_glaukoma >= THRESHOLD
    label = "Glaukoma (GON+)" if is_glaukoma else "Normal (GON-)"

    # Grad-CAM kelas glaukoma (indeks 1)
    heat = cam(input_tensor=x, targets=[ClassifierOutputTarget(1)])[0]
    overlay = show_cam_on_image(rgb, heat, use_rgb=True)

    buf = io.BytesIO()
    Image.fromarray(overlay).save(buf, format="PNG")
    gradcam_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    if is_glaukoma:
        deskripsi = (
            f"Model mendeteksi indikasi Glaukoma (GON+) dengan probabilitas {prob_glaukoma:.2%}. "
            "Area berwarna merah/kuning pada peta Grad-CAM menunjukkan wilayah citra (umumnya di sekitar optic disc) "
            "yang paling mendorong keputusan model ke kelas glaukoma."
        )
    else:
        deskripsi = (
            f"Model mengklasifikasikan citra sebagai Normal (GON-) dengan probabilitas glaukoma {prob_glaukoma:.2%}. "
            "Aktivasi Grad-CAM cenderung rendah atau menyebar tanpa fokus kuat yang mengarah ke glaukoma."
        )

    return {
        "prediksi": label,
        "probabilitas_glaukoma": round(prob_glaukoma, 4),
        "threshold": THRESHOLD,
        "deskripsi": deskripsi,
        "catatan": "Prototipe skrining berbasis XAI (DenseNet121 + Grad-CAM), bukan pengganti diagnosis dokter spesialis mata.",
        "gradcam_image": f"data:image/png;base64,{gradcam_b64}"
    }