from pathlib import Path
import argparse
import json
import numpy as np
import torch
from PIL import Image, ImageOps


def predict(image_path, model_dir):
    folder = Path(model_dir)
    settings = json.loads((folder / "model_info.json").read_text(encoding="utf-8"))
    size = settings["image_size"]
    with Image.open(image_path) as source:
        rgb = ImageOps.exif_transpose(source).convert("RGB")
        square = ImageOps.pad(rgb, (size, size), method=Image.Resampling.BILINEAR, color=(0, 0, 0))
    pixels = torch.from_numpy(np.array(square)).permute(2, 0, 1).float().div(255)
    mean = torch.tensor(settings["mean"]).view(3, 1, 1)
    std = torch.tensor(settings["std"]).view(3, 1, 1)
    batch = ((pixels - mean) / std).unsqueeze(0)
    model = torch.jit.load(str(folder / "selected_model.pt"), map_location="cpu").eval()
    with torch.inference_mode():
        scores = model(batch).softmax(dim=1)[0].tolist()
    return dict(zip(settings["class_names"], scores))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--model-dir", default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    result = predict(args.image, args.model_dir)
    print("Predicted label:", max(result, key=result.get))
    for label, score in sorted(result.items(), key=lambda pair: -pair[1]):
        print(f"{label:20s} {score:.1%}")
