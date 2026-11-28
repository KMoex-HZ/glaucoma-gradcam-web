import spaces
import gradio as gr
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

IMG_SIZE = 224
THRESHOLD = 0.5
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

# Load model di CPU saat startup
model = models.densenet121(weights=None)
model.classifier = nn.Sequential(
    nn.Dropout(0.2),
    nn.Linear(model.classifier.in_features, 2)
)
for m in model.modules():
    if isinstance(m, nn.ReLU):
        m.inplace = False

state_dict = torch.load("best_densenet121.pth", map_location="cpu")
model.load_state_dict(state_dict)
model.eval()

@spaces.GPU
def predict_glaucoma(input_img):
    if input_img is None:
        return None, "Silakan upload citra fundus terlebih dahulu."

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    cam = GradCAM(model=model, target_layers=[model.features.norm5])

    img = input_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    rgb = np.asarray(img, dtype=np.float32) / 255.0
    x = eval_tf(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        prob_glaukoma = float(torch.softmax(logits, dim=1)[0, 1].item())

    is_glaukoma = prob_glaukoma >= THRESHOLD
    label = "Glaukoma (GON+)" if is_glaukoma else "Normal (GON-)"

    heat = cam(input_tensor=x, targets=[ClassifierOutputTarget(1)])[0]
    overlay = show_cam_on_image(rgb, heat, use_rgb=True)
    overlay_pil = Image.fromarray(overlay)

    if is_glaukoma:
        deskripsi = (
            f"Prediksi: {label} | Probabilitas Glaukoma: {prob_glaukoma:.2%}\n\n"
            "Model mendeteksi indikasi Glaukoma (GON+). Area berwarna merah/kuning pada peta Grad-CAM "
            "menunjukkan wilayah citra (umumnya di sekitar optic disc) yang paling mendorong keputusan model ke kelas glaukoma.\n\n"
            "Catatan: Prototipe skrining berbasis XAI (DenseNet121 + Grad-CAM), bukan pengganti diagnosis dokter spesialis mata."
        )
    else:
        deskripsi = (
            f"Prediksi: {label} | Probabilitas Glaukoma: {prob_glaukoma:.2%}\n\n"
            "Model mengklasifikasikan citra sebagai Normal (GON-). Aktivasi Grad-CAM cenderung rendah atau menyebar "
            "tanpa fokus kuat yang mengarah ke glaukoma.\n\n"
            "Catatan: Prototipe skrining berbasis XAI (DenseNet121 + Grad-CAM), bukan pengganti diagnosis dokter spesialis mata."
        )

    return overlay_pil, deskripsi

demo = gr.Interface(
    fn=predict_glaucoma,
    inputs=gr.Image(type="pil", label="Upload Citra Fundus"),
    outputs=[
        gr.Image(type="pil", label="Visualisasi Grad-CAM"),
        gr.Textbox(label="Hasil Prediksi & Deskripsi", lines=6)
    ],
    title="Deteksi Glaukoma - DenseNet121 & Grad-CAM",
    api_name="predict"
)

if __name__ == "__main__":
    demo.launch()