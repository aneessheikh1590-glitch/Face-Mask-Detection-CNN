"""AI Face Mask Detector: OpenCV face localisation + a CNN trained from scratch."""
import gc
import os
from pathlib import Path

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"  # must be set before TensorFlow is imported

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageOps
from tensorflow import keras

st.set_page_config(page_title="AI Face Mask Detector", page_icon="😷", layout="wide")

IMG_SIZE = 128
CLASS_NAMES = ["Mask", "No Mask"]  # same order as in the training notebook
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "face_mask_cnn.keras"
REPORTS_DIR = BASE_DIR / "reports"

SMALL_FACE_RATIO = 0.10  # crop when the face covers less than 10% of the photo
CROP_MARGIN = 0.20
BLUR_LIMIT = 5.0  # variance of Laplacian; lower means blurrier
MAX_DETECT_SIDE = 1000  # large photos are shrunk for face detection only

st.markdown(
    """
    <style>
    .block-container {padding-top: 2.5rem; max-width: 1200px;}
    .card {border-radius: 14px; padding: 1.1rem 1.4rem; margin-bottom: 1rem;
           box-shadow: 0 4px 14px rgba(0,0,0,.12); border-left: 7px solid;}
    .card h3 {margin: 0; padding: 0;}
    .card p {margin: .35rem 0 0 0;}
    .mask {background: rgba(16,185,129,.15); border-color: #10b981;}
    .nomask {background: rgba(239,68,68,.15); border-color: #ef4444;}
    .badge {display: inline-block; border-radius: 999px; padding: .2rem .8rem;
            margin: 0 .35rem .5rem 0; font-size: .82rem;
            background: rgba(99,102,241,.16); border: 1px solid rgba(99,102,241,.45);}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return keras.models.load_model(MODEL_PATH, compile=False)


@st.cache_resource
def load_face_detector():
    path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(path)
    if detector.empty():
        raise RuntimeError("OpenCV face detector file could not be loaded.")
    return detector


def to_rgb(image):
    """Fix phone rotation and convert to RGB, exactly as in training."""
    return ImageOps.exif_transpose(image).convert("RGBA").convert("RGB")


def prepare(image):
    """128x128 uint8 batch. Scaling to 0-1 happens inside the model."""
    resized = image.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return np.array(resized, dtype=np.uint8)[None]


def predict_no_mask(image):
    """Probability of 'No Mask' from the single sigmoid output."""
    # A direct call is much lighter than model.predict() for a single image.
    return float(np.asarray(load_model()(prepare(image), training=False))[0, 0])


def detect_faces(image):
    """Return face boxes (left, top, right, bottom), largest first."""
    scale = min(1.0, MAX_DETECT_SIDE / max(image.size))
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    gray = cv2.cvtColor(np.array(image.resize(size)), cv2.COLOR_RGB2GRAY)
    found = load_face_detector().detectMultiScale(
        cv2.equalizeHist(gray), scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )
    boxes = [
        (int(x / scale), int(y / scale), int((x + w) / scale), int((y + h) / scale))
        for x, y, w, h in found
    ]
    return sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)


def face_ratio(image, box):
    return (box[2] - box[0]) * (box[3] - box[1]) / (image.width * image.height)


def crop_with_margin(image, box):
    left, top, right, bottom = box
    dx, dy = int((right - left) * CROP_MARGIN), int((bottom - top) * CROP_MARGIN)
    return image.crop((max(0, left - dx), max(0, top - dy),
                       min(image.width, right + dx), min(image.height, bottom + dy)))


def draw_boxes(image, boxes):
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    width = max(2, max(image.size) // 200)
    for index, box in enumerate(boxes):
        draw.rectangle(box, outline=(16, 185, 129) if index == 0 else (59, 130, 246), width=width)
    return annotated


def is_blurry(image):
    gray = np.array(image.convert("L").resize((256, 256)))
    return cv2.Laplacian(gray, cv2.CV_64F).var() < BLUR_LIMIT


def live_detection(auto_crop, threshold):
    left, right = st.columns(2, gap="large")

    with left:
        st.subheader("Input and face detection")
        uploaded = st.file_uploader("Upload an image (JPG, JPEG, PNG, WEBP)",
                                    type=["jpg", "jpeg", "png", "webp"])
    if uploaded is None:
        with right:
            st.info("Upload a photo to start. A clear, close-up, front-facing face works best.")
        return

    try:
        gc.collect()  # free the previous photo first (helps on low-RAM PCs)
        image = to_rgb(Image.open(uploaded))
        boxes = detect_faces(image) if auto_crop else []
    except Exception as error:
        with left:
            st.error(f"This image could not be processed. Upload a valid JPG, PNG or WEBP. Details: {error}")
        return

    cnn_input, input_note, cropped = image, "Full image", False
    if boxes and face_ratio(image, boxes[0]) < SMALL_FACE_RATIO:
        cnn_input, input_note, cropped = crop_with_margin(image, boxes[0]), "Cropped face", True

    with left:
        original_col, input_col = st.columns(2)
        with original_col:
            st.image(draw_boxes(image, boxes), width="stretch",
                     caption=f"Original ({len(boxes)} face(s) boxed)" if auto_crop else "Original")
        with input_col:
            st.image(cnn_input, width="stretch", caption=f"CNN input: {input_note}")
        if boxes:
            st.caption(f"Largest face covers {face_ratio(image, boxes[0]):.1%} of the photo. "
                       f"It is cropped when below {SMALL_FACE_RATIO:.0%}.")
        if len(boxes) > 1:
            st.caption("Only the largest face is considered.")

    with right:
        st.subheader("AI prediction")
        if st.button("Predict", type="primary", width="stretch"):
            st.session_state["predicted_file"] = uploaded.file_id
        if st.session_state.get("predicted_file") != uploaded.file_id:
            st.info("Click Predict to analyse this image.")
            return
        try:
            with st.spinner("Analysing..."):
                p_no_mask = predict_no_mask(cnn_input)
                p_full = predict_no_mask(image) if cropped else p_no_mask
        except Exception as error:
            st.error(f"The model could not run. Check models/face_mask_cnn.keras and "
                     f"requirements.txt. Details: {error}")
            return

        label = int(p_no_mask >= 0.5)
        confidence = p_no_mask if label else 1 - p_no_mask

        if auto_crop and not boxes:
            st.warning("**No face detected.** The result below uses the full image and is "
                       "reliable only for a close-up face. Otherwise upload a closer photo. "
                       "(The detector often misses faces covered by a mask.)")

        if cropped:
            st.info("**Distant photo:** the face is small, so only the cropped face is analysed. "
                    "A closer photo gives a more reliable result.")

        css, title, text = (
            ("nomask", "❌ No Mask Detected", "The CNN sees an uncovered face.") if label
            else ("mask", "✅ Mask Detected", "The CNN sees a covered lower face.")
        )
        if auto_crop and not boxes:
            title += " (face not verified)"
        st.markdown(f'<div class="card {css}"><h3>{title}</h3><p>{text}</p></div>',
                    unsafe_allow_html=True)

        st.metric("Confidence score", f"{confidence:.2%}")

        if confidence * 100 < threshold:
            st.warning(f"**Borderline result:** confidence is below {threshold}%. "
                       "Check lighting, angle and anything covering the face.")
        if cropped and int(p_full >= 0.5) != label:
            st.warning("**Uncertain:** the cropped face and the full image give different "
                       "answers. Please verify with a closer photo.")
        if is_blurry(cnn_input):
            st.warning("**Blurry image:** the result may be unreliable. Upload a sharper photo.")

        # Plain HTML bars: no extra browser files and no dataframe conversion needed.
        st.markdown("**Probability breakdown**")
        for name, value, color in zip(CLASS_NAMES, (1 - p_no_mask, p_no_mask), ("#10b981", "#ef4444")):
            st.markdown(
                f'<div style="display:flex;justify-content:space-between"><span>{name}</span>'
                f'<span>{value:.2%}</span></div>'
                f'<div style="background:rgba(128,128,128,.25);border-radius:6px;margin-bottom:.7rem">'
                f'<div style="width:{value * 100:.2f}%;height:12px;border-radius:6px;'
                f'background:{color}"></div></div>',
                unsafe_allow_html=True,
            )


def model_performance():
    st.subheader("Test set results (588 unseen images, full-image input)")
    for column, (name, value) in zip(
        st.columns(4),
        [("Accuracy", "95.07%"), ("Precision", "92.91%"), ("Recall", "96.68%"), ("F1-score", "94.76%")],
    ):
        column.metric(name, value)
    st.caption("Precision, recall and F1 are for the No Mask class. "
               "These scores do not include the face-cropping step.")

    plots = [("accuracy_plot.png", "Training vs validation accuracy"),
             ("loss_plot.png", "Training vs validation loss"),
             ("confusion_matrix.png", "Confusion matrix (test set)")]
    for column, (filename, caption) in zip(st.columns(3), plots):
        path = REPORTS_DIR / filename
        if path.exists():
            column.image(str(path), caption=caption, width="stretch")
        else:
            column.warning(f"Missing file: reports/{filename}")


def about():
    st.subheader("How it works")
    st.markdown(
        """
1. **Load:** the photo is rotated correctly and converted to RGB.
2. **Find the face:** an OpenCV Haar Cascade boxes faces. If the largest one covers less than 10%
   of the photo, it is cropped with a 20% margin.
3. **Resize:** the CNN input becomes 128x128 pixels. The model scales pixels to 0-1 itself.
4. **Classify:** 4 Conv2D + MaxPooling blocks (32, 64, 128, 128), then Flatten, Dense(128),
   Dropout(0.5) and one sigmoid output. 0.5 or higher means No Mask.

**Dataset:** chandrikadeb7/Face-Mask-Detection. 3,914 images after removing duplicates,
split 70% train, 15% validation, 15% test.
        """
    )
    with st.expander("Model Limitations & How It Works", expanded=True):
        st.markdown(
            """
- **Lower-face occlusion:** a cup, hand, phone or scarf over the mouth can look like a mask.
- **Heavy beards:** a thick, dark beard can resemble a dark cloth mask.
- **High confidence is not proof:** the model can be confidently wrong.
- **Face detector:** Haar Cascade works best on frontal faces and often misses masked faces.
  It can also box something that is not a face. Check the CNN input preview.
- **Mask position:** a mask worn below the nose is not a separate class.
            """
        )


with st.sidebar:
    st.title("😷 Project Overview")
    st.markdown("Detects whether a person is wearing a face mask.")
    st.markdown('<span class="badge">CNN from scratch</span><span class="badge">128x128 RGB</span>'
                '<span class="badge">OpenCV</span><span class="badge">95.07% test accuracy</span>',
                unsafe_allow_html=True)
    mode = st.toggle("Auto-Crop Face (OpenCV)", value=True,
                     help="Off = raw image prediction without face detection.")
    threshold = st.slider("Borderline warning below (%)", 50, 95, 75, 5)
    st.subheader("Architecture")
    st.markdown("Input 128x128x3\n\n4 x (Conv2D + MaxPooling): 32, 64, 128, 128\n\n"
                "Flatten, Dense(128), Dropout(0.5), Sigmoid")
    st.caption("Plots and scores are in the Model Performance tab.")
    st.caption("Developed by Muhammad Anees")

st.title("AI Face Mask Detector")
st.caption("Deep learning application with automatic face localisation")

tab_live, tab_performance, tab_about = st.tabs(
    ["🔍 Live Detection", "📊 Model Performance", "ℹ️ About & Limitations"]
)
with tab_live:
    live_detection(mode, threshold)
with tab_performance:
    model_performance()
with tab_about:
    about()
