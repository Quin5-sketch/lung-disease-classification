---
title: Lung Disease Classification
emoji: 🫁
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
---

# Lung disease classification

PAI104 Advanced Deep Learning project. Upload a de-identified JPG or PNG chest X-ray to preview the image and view five scores from the trained MobileNetV3-Small. The expandable comparison uses the results exported from the same Colab run. The recorded example is a saved figure.

The predictor loads the included TorchScript model on CPU. It preserves aspect ratio with black padding to 224 × 224, applies the normalization stored in `model_info.json`, and selects the highest softmax score. This educational prototype was evaluated on the supplied image splits. Its scores have not been calibrated for clinical use.

## Deploy on Hugging Face Spaces

Create a Docker Space with CPU hardware. Upload the extracted files directly to its repository root, including this README and Dockerfile. Commit them together. Once the build finishes and the Space says **Running**, open the **App** tab to test an upload.

## Run on your laptop

Use Python 3.11 in a virtual environment on Windows or Linux x86-64. Run these commands from the extracted folder.

```text
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

[Kaggle dataset](https://www.kaggle.com/datasets/omkarmanohardalvi/lungs-disease-dataset-4-types) · [Docker Spaces documentation](https://huggingface.co/docs/hub/spaces-sdks-docker)
