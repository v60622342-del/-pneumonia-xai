"""Explainable pneumonia detection: Streamlit deployment of the MSc artefact.

The model, decision threshold and calibration temperature are all read from the
checkpoint produced by the training notebook, so this app and the figures in the report
cannot drift apart. Nothing is hard-coded here that the notebook did not export.
"""
from __future__ import annotations

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image
from torchvision import models, transforms

st.set_page_config(page_title="Explainable Pneumonia Detection",
                   page_icon=":lungs:", layout="wide")

DEVICE = torch.device("cpu")          # Streamlit Community Cloud has no GPU
CHECKPOINT_PATH = "model.pt"


# ----------------------------------------------------------------- architecture
class BaselineCNN(nn.Module):
    def __init__(self, dropout: float = 0.4):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 32), block(32, 64),
                                      block(64, 128), block(128, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(256, 1))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x))).squeeze(1)


def disable_inplace_activations(model: nn.Module) -> nn.Module:
    """Grad-CAM registers a full backward hook; an in-place activation invalidates it."""
    for module in model.modules():
        if hasattr(module, "inplace"):
            module.inplace = False
    return model


def build_model(architecture: str) -> nn.Module:
    if architecture == "baseline_cnn":
        return disable_inplace_activations(BaselineCNN())
    if architecture == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, 1))
    elif architecture == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        model.classifier = nn.Sequential(nn.Dropout(0.3),
                                         nn.Linear(model.classifier[1].in_features, 1))
    else:
        raise ValueError(architecture)
    disable_inplace_activations(model)
    inner = model.forward
    model.forward = lambda x: inner(x).squeeze(1)
    return model


def target_layer(model, architecture):
    if architecture == "baseline_cnn":
        return model.features[-1][-2]
    if architecture == "resnet50":
        return model.layer4[-1]
    return model.features[-1]


@st.cache_resource(show_spinner="Loading model ...")
def load_everything():
    """Loaded once per container, not once per interaction."""
    ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=True)
    model = build_model(ckpt["architecture"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(DEVICE).eval()
    tf = transforms.Compose([
        transforms.Resize((ckpt["image_size"], ckpt["image_size"]),
                          interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    return model, target_layer(model, ckpt["architecture"]), tf, ckpt


MODEL, LAYER, TRANSFORM, CKPT = load_everything()
ARCHITECTURE = CKPT["architecture"]
THRESHOLD = float(CKPT["threshold"])            # operating point, calibrated scale
RAW_THRESHOLD = float(CKPT["raw_threshold"])    # the same point, raw sigmoid scale
TEMPERATURE = float(CKPT["temperature"])
IMAGE_SIZE = int(CKPT["image_size"])

# Grad-CAM compares logits, so the operating point has to be expressed in logit space.
# Signing at zero would mean signing at p = 0.5, which is not where this model decides:
# every image with a raw probability between 0.102 and 0.5 would be reported as Pneumonia
# while the heatmap explained Normal.
RAW_LOGIT_THRESHOLD = float(np.log(RAW_THRESHOLD / (1.0 - RAW_THRESHOLD)))

DISCLAIMER = (
    "**Decision support only. This tool does not provide a diagnosis.** Any clinical "
    "decision requires assessment by a qualified clinician. The model was trained on "
    "paediatric chest radiographs (ages 1-5) from a single centre; it has not been "
    "validated on adults, and it has not been validated on images from other "
    "institutions. The heatmap shows where the model attended and is not a marker of "
    "pathology."
)


# ---------------------------------------------------------------------- Grad-CAM
def grad_cam(tensor: torch.Tensor) -> np.ndarray:
    """Saliency for the class the model actually reports at its operating threshold."""
    store: dict[str, torch.Tensor] = {}
    h1 = LAYER.register_forward_hook(lambda m, i, o: store.__setitem__("a", o.detach()))
    h2 = LAYER.register_full_backward_hook(
        lambda m, gi, go: store.__setitem__("g", go[0].detach()))
    try:
        MODEL.zero_grad(set_to_none=True)
        logit = MODEL(tensor)
        sign = torch.where(logit >= RAW_LOGIT_THRESHOLD, 1.0, -1.0).detach()
        (logit * sign).sum().backward()
        weights = store["g"].mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * store["a"]).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=tensor.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        spread = float(cam.max() - cam.min())      # ndarray.ptp was removed in NumPy 2
        return (cam - cam.min()) / (spread + 1e-8)
    finally:
        h1.remove()
        h2.remove()


def analyse(image: Image.Image):
    rgb = image.convert("RGB")
    tensor = TRANSFORM(rgb).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logit = MODEL(tensor)
    raw_probability = float(torch.sigmoid(logit).item())
    probability = float(torch.sigmoid(logit / TEMPERATURE).item())

    cam = grad_cam(tensor)
    base = np.asarray(rgb.resize((IMAGE_SIZE, IMAGE_SIZE))).astype(np.float32) / 255.0
    heat = colormaps["jet"](cam)[..., :3]          # cm.get_cmap was removed in matplotlib 3.9
    overlay = np.clip(0.55 * base + 0.45 * heat, 0.0, 1.0)

    label = "Pneumonia" if probability >= THRESHOLD else "Normal"
    return label, probability, raw_probability, (overlay * 255).astype(np.uint8)


# ------------------------------------------------------------------- presentation
st.title("Explainable pneumonia detection in chest X-rays")
st.caption(
    f"`{ARCHITECTURE}` fine-tuned on paediatric chest radiographs. Reports a "
    f"temperature-calibrated probability (T = {TEMPERATURE:.2f}) against an operating "
    f"threshold of {THRESHOLD:.3f} fitted on validation data, with a Grad-CAM map of the "
    f"evidence behind the reported class."
)
st.warning(DISCLAIMER)

left, right = st.columns(2, gap="large")

with left:
    upload = st.file_uploader("Chest radiograph", type=["png", "jpg", "jpeg"],
                              label_visibility="visible")
    if upload is not None:
        st.image(upload, caption="Input", use_container_width=True)

with right:
    if upload is None:
        st.info("Upload a frontal chest radiograph to begin.")
    else:
        label, probability, raw_probability, overlay = analyse(Image.open(upload))

        st.metric("Prediction", label,
                  delta=f"{probability:.3f} calibrated probability of pneumonia",
                  delta_color="off")
        # The bar is on the calibrated scale, the same scale as the threshold below it.
        st.progress(min(max(probability, 0.0), 1.0))
        st.caption(
            f"Operating threshold {THRESHOLD:.3f} on the calibrated scale, equivalently "
            f"{RAW_THRESHOLD:.3f} on the raw sigmoid output, which for this image reads "
            f"{raw_probability:.3f}."
        )
        st.image(overlay, caption="Grad-CAM: model attention, not pathology",
                 use_container_width=True)

with st.expander("Interpretation and limitations"):
    st.markdown(
        f"{DISCLAIMER}\n\n"
        "The operating threshold was fixed by Youden's J on the validation partition "
        "before the test partition was opened, and the calibration temperature was "
        "fitted on the same partition. Because the training loss was reweighted for "
        "class imbalance, the probability scale is compressed towards zero and the "
        "default 0.5 cut-off would be badly wrong for this model.\n\n"
        "The heatmap marks regions whose activations most increased the reported "
        "class's logit. It is not a lesion segmentation, and no localisation ground "
        "truth exists for this dataset. Faithfulness was assessed by parameter "
        "randomisation, a deletion curve and a peripheral-mass test rather than by "
        "visual plausibility; the deletion test in particular returned only a 2.8 per "
        "cent margin over random ordering.\n\n"
        "A geometric confound is documented in the accompanying report: native image "
        "dimensions in the source archive separate the two classes at AUC 0.909 on "
        "their own, against 0.997 for this model, so part of the measured performance "
        "may rest on acquisition geometry rather than on pathology."
    )
