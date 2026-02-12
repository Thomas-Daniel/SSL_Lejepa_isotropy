import torch
import numpy as np
import torchvision
from tqdm import tqdm
from torchvision import transforms, datasets
from mapminer import models 

device = "cuda" if torch.cuda.is_available() else "cpu"
model = models.DINOv3(pretrained=False) 

ckpt_url = "https://huggingface.co/datasets/gajeshladharai/artifacts/resolve/main/core-jepa/lejepa-l.pt"
ckpt = torch.hub.load_state_dict_from_url(ckpt_url, map_location='cpu')

model.load_state_dict(
    {k.replace('encoder.model.', 'model.'): v for k, v in ckpt.items()},
    strict=False
)
model = model.to(device).eval()

preprocess = transforms.Compose([
    transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])

full_dataset = datasets.EuroSAT(root="./data", download=True, transform=preprocess)
indices = torch.arange(10000) 
audit_dataset = torch.utils.data.Subset(full_dataset, indices)
dataloader = torch.utils.data.DataLoader(audit_dataset, batch_size=64, shuffle=False)

all_embeddings = []
all_labels = []

print(f"Starting extraction for Core-JEPA (ViT-L) on EuroSAT...")
with torch.inference_mode():
    for images, labels in tqdm(dataloader):
        images = images.to(device)
        raw_features = model(images) 
        embeddings = raw_features.mean(dim=[-2, -1]) 
        
        all_embeddings.append(embeddings.cpu())
        all_labels.append(labels)

X = torch.cat(all_embeddings, dim=0).numpy()
Y = torch.cat(all_labels, dim=0).numpy()

np.save("lejepa_l_eurosat_embeddings.npy", X)
np.save("lejepa_l_eurosat_labels.npy", Y)

print(f"Core-JEPA EuroSAT features saved! Shape: {X.shape}")