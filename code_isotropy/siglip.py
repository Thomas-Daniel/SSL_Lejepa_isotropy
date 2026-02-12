import os
from pathlib import Path
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor
import numpy as np

CKPT = "google/siglip2-large-patch16-384"
DATASET = "uoft-cs/cifar100"
BATCH_SIZE = 128
OUT_DIR = Path("embeddings")

device = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModel.from_pretrained(CKPT, device_map="auto").eval()
processor = AutoProcessor.from_pretrained(CKPT)


def collate_fn(examples):
    """Prepare a batch of images + labels for SigLIP."""
    images = [ex["img"].convert("RGB") for ex in examples]
    labels = torch.tensor([ex["fine_label"] for ex in examples])
    inputs = processor(images=images, return_tensors="pt")
    return inputs, labels


def embed_split(split: str):
    dataset = load_dataset(DATASET, split=split)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
    )

    all_embeddings = []
    all_labels = []

    with torch.inference_mode():
        for inputs, labels in tqdm(dataloader, desc=f"Embedding {split}"):
            inputs = {k: v.to(device) for k, v in inputs.items()}
            embeddings = model.get_image_features(**inputs)
            all_embeddings.append(embeddings.cpu())
            all_labels.append(labels)

    X = torch.cat(all_embeddings, dim=0).numpy()
    Y = torch.cat(all_labels, dim=0).numpy()
    return X


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_tag = CKPT.split("/")[-1]

    X= embed_split("test")
    np.save(
        OUT_DIR / f"cifar100_{ckpt_tag}.npy",
        X)
    print(f"Saved split: {X.shape[0]} embeddings -> {OUT_DIR}")


if __name__ == "__main__":
    main()