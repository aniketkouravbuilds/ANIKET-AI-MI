import os
import zipfile
from pathlib import Path
import joblib
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
import torch
import torchvision.models as models
import torchvision.transforms as transforms

CLASSES = ["wet", "dry", "recyclable"]
DATA_DIR = Path("dataset")
ZIP_PATH = Path("dataset.zip")
MODEL_PATH = Path("waste_model.joblib")


def ensure_dataset_dir() -> Path:
    if DATA_DIR.exists() and any((DATA_DIR / c).exists() for c in CLASSES):
        return DATA_DIR
    if ZIP_PATH.exists():
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            zf.extractall(".")
        if (Path("waste-sorter") / "dataset").exists():
            return Path("waste-sorter") / "dataset"
    return DATA_DIR


def load_images(base_dir: Path):
    images, labels = [], []
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    for idx, cls in enumerate(CLASSES):
        folder = base_dir / cls
        if not folder.exists():
            continue
        for p in sorted(folder.rglob("*")):
            if p.suffix.lower() in exts:
                try:
                    with Image.open(p) as img:
                        images.append(img.convert("RGB"))
                        labels.append(idx)
                except Exception:
                    continue
    return images, np.array(labels, dtype=np.int64)


def get_extractor(device: str):
    weights = models.MobileNet_V2_Weights.DEFAULT
    model = models.mobilenet_v2(weights=weights)
    model.classifier = torch.nn.Identity()
    model.eval().to(device)
    preprocess = weights.transforms()
    return model, preprocess


@torch.no_grad()
def extract_features(images, model, preprocess, device: str, batch_size: int = 32) -> np.ndarray:
    feats = []
    for i in range(0, len(images), batch_size):
        batch = [preprocess(img) for img in images[i : i + batch_size]]
        tensor = torch.stack(batch).to(device)
        out = model(tensor).cpu().numpy()
        feats.append(out)
    return np.vstack(feats)


def train_and_save():
    base_dir = ensure_dataset_dir()
    images, labels = load_images(base_dir)
    if len(set(labels)) < 2 or len(images) < 6:
        raise RuntimeError(
            "Need images in at least 2 of dataset/wet, dataset/dry, dataset/recyclable before training."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    extractor, preprocess = get_extractor(device)
    X = extract_features(images, extractor, preprocess, device)

    X_train, X_test, y_train, y_test = train_test_split(
        X, labels, test_size=0.2, random_state=42, stratify=labels
    )

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    acc = float(accuracy_score(y_test, preds))
    cm = confusion_matrix(y_test, preds, labels=[0, 1, 2]).tolist()

    payload = {
        "classes": CLASSES,
        "clf": clf,
        "test_accuracy": acc,
        "confusion_matrix": cm,
        "num_samples": len(images),
    }
    joblib.dump(payload, MODEL_PATH)
    return payload


if __name__ == "__main__":
    info = train_and_save()
    print(f"Trained on {info['num_samples']} images | Test accuracy: {info['test_accuracy']:.2%}")
