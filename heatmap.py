import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision

CLASSES = ["Biting", "Feeding", "Fighting", "Mating protest", "Sleeping"]
EXTENT = [0, 2, 0, 31.25]
device = "cuda" if torch.cuda.is_available() else "cpu"

y = pd.read_csv("data/y.csv")
rows = np.flatnonzero(y.fold == 4)
x = np.load("data/x.npy", mmap_mode="r")[rows].astype(np.float32)
labels = y.label.to_numpy()[rows]

model = torchvision.models.resnet18()
model.fc = nn.Linear(512, len(CLASSES))
model.maxpool = nn.Identity()
model.load_state_dict(torch.load("data/model.pt"))
model.to(device).eval()
features = nn.Sequential(*list(model.children())[:-3])


def heatmaps(images):
    images = torch.from_numpy(images).to(device) / 40 + 1
    maps = features(images[:, None].repeat(1, 3, 1, 1))
    scores = model.fc(model.layer4(maps).mean((2, 3)))
    guesses = scores.argmax(1)
    gradients = torch.autograd.grad(scores[range(len(images)), guesses].sum(), maps)[0]
    heat = (gradients.mean((2, 3), keepdim=True) * maps).sum(1).relu()
    heat = nn.functional.interpolate(heat[:, None], size=(128, 256), mode="bilinear")[:, 0]
    heat = heat / (heat.amax((1, 2), keepdim=True) + 1e-8)
    return heat.detach().cpu(), guesses.cpu()


heat, guesses = [], []
for start in range(0, len(x), 64):
    h, g = heatmaps(x[start:start + 64])
    heat.append(h)
    guesses.append(g)
heat, guesses = torch.cat(heat).numpy(), torch.cat(guesses).numpy()

os.makedirs("figures/heatmaps", exist_ok=True)
figure, axes = plt.subplots(2, 5, figsize=(20, 7), sharex=True, sharey=True)
for i, name in enumerate(CLASSES):
    axes[0, i].imshow(x[labels == i].mean(0), origin="lower", aspect="auto", extent=EXTENT)
    axes[1, i].imshow(heat[labels == i].mean(0), origin="lower", aspect="auto", extent=EXTENT, cmap="jet")
    axes[0, i].set_title(f"{name} ({(labels == i).sum()} calls)")
    axes[1, i].set_xlabel("seconds")
axes[0, 0].set_ylabel("average picture, kHz")
axes[1, 0].set_ylabel("average heatmap, kHz")
plt.savefig("figures/heatmaps/average.png", bbox_inches="tight")

random_numbers = np.random.default_rng(0)
for i, name in enumerate(CLASSES):
    for n, row in enumerate(random_numbers.choice(np.flatnonzero(labels == i), 4, replace=False)):
        figure, (left, right) = plt.subplots(1, 2, figsize=(14, 4), sharey=True)
        left.imshow(x[row], origin="lower", aspect="auto", extent=EXTENT, cmap="magma", vmin=-80, vmax=0)
        right.imshow(x[row], origin="lower", aspect="auto", extent=EXTENT, cmap="gray", vmin=-80, vmax=0)
        right.imshow(heat[row], origin="lower", aspect="auto", extent=EXTENT, cmap="jet", alpha=0.4)
        left.set_title(f"true: {name}")
        right.set_title(f"network's guess: {CLASSES[guesses[row]]}")
        left.set_xlabel("seconds")
        right.set_xlabel("seconds")
        left.set_ylabel("kHz")
        plt.savefig(f"figures/heatmaps/{name} {n + 1}.png", bbox_inches="tight")
        plt.close()
