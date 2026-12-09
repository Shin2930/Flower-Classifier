"""
app.py - Step 7: AI Application (Streamlit).

The user uploads a flower image, picks a model (Baseline CNN or
MobileNetV2 transfer learning), and gets the predicted class with a
confidence score plus a Top-3 breakdown. Multiple images can be
compared side by side.

Run:
    streamlit run app/app.py
"""
import sys
from pathlib import Path

import streamlit as st
import torch
from PIL import Image

# make the src/ package importable
SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from config import MODELS_DIR, IMG_SIZE, PREPARED            # noqa: E402
from models import BaselineCNN, MobileNetV2Transfer          # noqa: E402

MODEL_INFO = {
    "baseline":  "Baseline CNN (scratch)",
    "mobilenet": "MobileNetV2 (transfer learning)",
}


@st.cache_resource
def load_model(key: str, n_classes: int):
    cls = BaselineCNN if key == "baseline" else MobileNetV2Transfer
    model = cls(n_classes)
    ckpt = MODELS_DIR / f"{key}_best.pth"
    if not ckpt.exists():
        st.error(f"Missing {ckpt.name}. "
                 f"Run `python src/train.py --model {key}` first.")
        st.stop()
    model.load_state_dict(torch.load(str(ckpt), map_location="cpu",
                                     weights_only=True))
    model.eval()
    return model


@st.cache_resource
def get_class_names():
    """Class names in MODEL index order (alphabetical folder order, exactly
    what ImageFolder used during training - the same value train.py and
    evaluate.py get from their loaders).
    """
    train_dir = PREPARED / "train"
    if not train_dir.exists():
        st.error("data/prepared/train not found - run `python src/data_prep.py` first.")
        st.stop()
    return sorted(d.name for d in train_dir.iterdir() if d.is_dir())


def preprocess(img: Image.Image):
    from torchvision import transforms
    t = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    return t(img.convert("RGB")).unsqueeze(0)


def predict(model, device, img):
    with torch.no_grad():
        out = model(preprocess(img).to(device))
        return torch.softmax(out, dim=1).squeeze(0).cpu().numpy()


def main():
    st.set_page_config(page_title="Flower Classifier", page_icon="🌸",
                      layout="wide")
    st.title("🌸 Flower Classifier - AI Application")
    st.caption("PBL Project 1: Image Classification - identifies one of "
               "10 flower species with Deep Learning.")

    model_key = st.sidebar.radio(
        "Choose model", list(MODEL_INFO.keys()),
        format_func=lambda k: MODEL_INFO[k],
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names = get_class_names()
    model = load_model(model_key, len(class_names)).to(device)

    col1, col2 = st.columns([2, 3])
    with col1:
        st.subheader("1. Upload a flower image")
        uploaded = st.file_uploader("Pick a jpg / png",
                                    type=["jpg", "jpeg", "png"])
        if uploaded is None:
            st.info("Upload an image to get started.")
            return
        img = Image.open(uploaded)
        st.image(img, caption="uploaded image")

        st.subheader("2. Prediction")
        probs = predict(model, device, img)
        order = probs.argsort()[::-1]
        label, conf = class_names[order[0]], float(probs[order[0]])
        st.success(f"**Predicted: {label}** (confidence {conf:.1%})")

        st.markdown("**Top 3:**")
        for i in order[:3]:
            st.progress(float(probs[i]),
                        text=f"{class_names[i]} - {probs[i]:.1%}")
        st.caption(f"Model: {MODEL_INFO[model_key]} | Device: {device}")

    with col2:
        st.subheader("Compare multiple images")
        demos = st.file_uploader("(optional) several images",
                                type=["jpg", "jpeg", "png"],
                                accept_multiple_files=True)
        if demos:
            cols = st.columns(3)
            for c, f in zip(cols, demos[:6]):
                im = Image.open(f)
                p = predict(model, device, im)
                i = int(p.argmax())
                c.image(im)
                c.caption(f"{class_names[i]} ({p[i]:.0%})")


if __name__ == "__main__":
    main()
