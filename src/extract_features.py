from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import os
os.environ["TORCH_HOME"] = os.path.abspath("models_cache")
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

MANIFEST_CSV = Path("features/clean_manifest.csv")
OUT_DIR = Path("features")
BATCH_SIZE = 64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])


class WasteDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.paths = df["path"].tolist()
        self.labels = [0 if l == "O" else 1 for l in df["label"].tolist()]  # O=0, R=1

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return TRANSFORM(img), self.labels[idx]


def build_extractor(name: str) -> nn.Module:
    if name == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = nn.Identity()  # Output: 512-dim vector
    elif name == "mobilenetv2":
        model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        model.classifier = nn.Identity()  # Output: 1280-dim vector
    elif name == "densenet121":
        model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        model.classifier = nn.Identity()  # Output: 1024-dim vector
    else:
        raise ValueError(f"Unknown model: {name}")

    model.eval()
    return model.to(DEVICE)


@torch.no_grad()
def extract(model: nn.Module, loader: DataLoader, desc: str):
    feats, labels = [], []
    for imgs, y in tqdm(loader, desc=desc):
        imgs = imgs.to(DEVICE)
        out = model(imgs)
        feats.append(out.cpu().numpy())
        labels.append(y.numpy())
    return np.vstack(feats), np.concatenate(labels)


def main():
    print(f"Using device: {DEVICE}")
    df = pd.read_csv(MANIFEST_CSV)
    train_df = df[df["split"] == "TRAIN"].reset_index(drop=True)
    test_df = df[df["split"] == "TEST"].reset_index(drop=True)

    train_loader = DataLoader(WasteDataset(train_df), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(WasteDataset(test_df), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    for model_name in ["resnet18", "mobilenetv2", "densenet121"]:
        print(f"\n=== Extracting features with {model_name} ===")
        model = build_extractor(model_name)

        X_train, y_train = extract(model, train_loader, f"{model_name} TRAIN")
        X_test, y_test = extract(model, test_loader, f"{model_name} TEST")

        np.save(OUT_DIR / f"{model_name}_X_train.npy", X_train)
        np.save(OUT_DIR / f"{model_name}_y_train.npy", y_train)
        np.save(OUT_DIR / f"{model_name}_X_test.npy", X_test)
        np.save(OUT_DIR / f"{model_name}_y_test.npy", y_test)

        print(f"Saved {model_name}: X_train={X_train.shape}, X_test={X_test.shape}")


if __name__ == "__main__":
    main()