import csv
import json
from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from predict import predict


ROOT = Path(__file__).resolve().parent
MODEL_INFO = json.loads((ROOT / "model_info.json").read_text(encoding="utf-8"))
MAX_PIXELS = 25_000_000


def preview_image(data):
    with Image.open(BytesIO(data), formats=("PNG", "JPEG")) as source:
        if source.width * source.height > MAX_PIXELS:
            raise ValueError("Choose an image under 25 megapixels.")
        if getattr(source, "n_frames", 1) != 1:
            raise ValueError("Choose a single-frame chest X-ray.")
        preview = ImageOps.exif_transpose(source).convert("RGB")
        preview.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
        return preview


def show_prediction(upload):
    data = upload.getvalue()
    try:
        preview = preview_image(data)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        st.error("This image could not be opened. Choose a readable JPG or PNG.")
        return
    except ValueError as error:
        st.error(str(error))
        return

    with st.spinner("Classifying the X-ray…"):
        scores = predict(BytesIO(data), ROOT)
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    image_panel, results_panel = st.columns([1.15, 1], gap="large")
    with image_panel:
        st.subheader("Uploaded X-ray")
        st.image(preview, width="stretch")
    with results_panel:
        st.subheader("Predicted class")
        st.metric(ordered[0][0], f"{ordered[0][1]:.1%}")
        for label, score in ordered:
            st.progress(float(score), text=f"{label} · {score:.1%}")
        st.caption("Scores are the five softmax outputs for this image.")


def show_study():
    with st.expander("View the model comparison"):
        with (ROOT / "model_comparison.csv").open(encoding="utf-8", newline="") as source:
            rows = list(csv.DictReader(source))
        summary = [
            {"Model": row["model"],
             "Validation macro-F1": f"{float(row['val_macro_f1']):.2%}",
             "Test accuracy": f"{float(row['accuracy']):.2%}",
             "Test macro-F1": f"{float(row['macro_f1']):.2%}"}
            for row in rows
        ]
        st.table(summary)
        st.caption("Selection used validation macro-F1. Test scores use 2,025 held-out images.")
    with st.expander("View the recorded Colab example"):
        st.image(str(ROOT / "demo_prediction.png"), width="stretch",
                 caption="Saved during evaluation on a held-out X-ray.")


def main():
    st.set_page_config(page_title="Lung disease classification", layout="centered")
    st.title("Lung disease classification")
    st.write("Upload a de-identified chest X-ray to compare scores across five dataset labels.")
    st.caption(f"{MODEL_INFO['model']} · PAI104 Advanced Deep Learning · Educational use only")
    upload = st.file_uploader("Chest X-ray", type=["jpg", "jpeg", "png"], max_upload_size=12)
    if upload is not None:
        show_prediction(upload)
    st.divider()
    show_study()


if __name__ == "__main__":
    main()
