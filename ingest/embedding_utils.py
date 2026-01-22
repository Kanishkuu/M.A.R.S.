import torch
import open_clip
from PIL import Image

device = "cuda" if torch.cuda.is_available() else "cpu"

model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32",
    pretrained="laion2b_s34b_b79k"
)
tokenizer = open_clip.get_tokenizer("ViT-B-32")

model = model.to(device).eval()

def embed_image(image_path):
    image = preprocess(Image.open(image_path).convert("RGB"))
    image = image.unsqueeze(0).to(device)
    with torch.no_grad():
        return model.encode_image(image).cpu().numpy()[0]

def embed_text(text):
    tokens = tokenizer([text]).to(device)
    with torch.no_grad():
        return model.encode_text(tokens).cpu().numpy()[0]
