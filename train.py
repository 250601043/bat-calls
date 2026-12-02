import os
import random
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

CLASSES = ["Biting", "Feeding", "Fighting", "Mating protest", "Sleeping"]
device = "cuda" if torch.cuda.is_available() else "cpu"
random.seed(0)
torch.manual_seed(0)

x = torch.from_numpy(np.load("data/x.npy"))
y = pd.read_csv("data/y.csv")
labels = torch.tensor(y.label.to_numpy())
hours = torch.tensor(y.hour.to_numpy())


def loader(rows, train):
    rows = torch.tensor(rows.to_numpy())
    return DataLoader(TensorDataset(x[rows], labels[rows], hours[rows]), batch_size=64, shuffle=train)


def blank_strips(images):
    for image in images:
        f, t = random.randrange(112), random.randrange(240)
        image[f:f + random.randrange(17)] = -80
        image[:, t:t + random.randrange(17)] = -80
    return images


def run(images):
    images = images.to(device).float() / 40 + 1
    return model(images[:, None].repeat(1, 3, 1, 1))


def predict(data):
    model.eval()
    truth, guesses, loss = [], [], 0
    with torch.no_grad():
        for images, target, hour in data:
            scores = run(images)
            loss += loss_function(scores, target.to(device)).item() * len(target)
            truth += target.tolist()
            guesses += (scores.softmax(1).cpu() * clock[hour]).topk(2).indices.tolist()
    return np.array(truth), np.array(guesses), loss / len(truth)


def accuracy(truth, guesses, n):
    return (truth[:, None] == guesses[:, :n]).any(1).mean()


run_name = "test days" if "test" in sys.argv else "cross-validation"
folds = [-1] if run_name == "test days" else range(5)
all_truth, all_guesses, history = [], [], []
for fold in folds:
    name = "test days" if fold == -1 else f"fold {fold + 1}"
    rows = (y.fold >= 0) & (y.fold != fold)
    train = loader(rows, True)
    val = loader(y.fold == fold, False)
    clock = pd.crosstab(y.hour[rows], y.label[rows]) + 1
    clock = torch.tensor((clock / clock.sum()).to_numpy())
    model = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    model.fc = nn.Linear(512, len(CLASSES))
    model.to(device)
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)

    _, _, train_loss = predict(train)
    _, _, val_loss = predict(val)
    history.append((0, train_loss, val_loss))
    for epoch in range(4):
        model.train()
        for images, target, _ in train:
            loss = loss_function(run(blank_strips(images)), target.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()
        truth, guesses, train_loss = predict(train)
        train_accuracy = accuracy(truth, guesses, 1)
        truth, guesses, val_loss = predict(val)
        history.append((epoch + 1, train_loss, val_loss))
        print(f"{name}, epoch {epoch + 1}: train loss {train_loss:.3f}, validation loss {val_loss:.3f}, train accuracy {train_accuracy:.3f}, validation accuracy {accuracy(truth, guesses, 1):.3f}, within two guesses {accuracy(truth, guesses, 2):.3f}", flush=True)
    if fold == 4:
        torch.save(model.state_dict(), "data/model.pt")
    all_truth += truth.tolist()
    all_guesses += guesses.tolist()

truth, guesses = np.array(all_truth), np.array(all_guesses)
counts = np.sort(np.bincount(truth))[::-1]
print(classification_report(truth, guesses[:, 0], target_names=CLASSES, digits=3))
print(confusion_matrix(truth, guesses[:, 0]))
print(f"one guess: model {accuracy(truth, guesses, 1):.3f}, blind guess {counts[0] / len(truth):.3f}")
print(f"two guesses: model {accuracy(truth, guesses, 2):.3f}, blind guess {counts[:2].sum() / len(truth):.3f}")
for i, name in enumerate(CLASSES):
    print(f"{name} within two guesses: {accuracy(truth[truth == i], guesses[truth == i], 2):.3f}")

os.makedirs("figures", exist_ok=True)
ConfusionMatrixDisplay.from_predictions(truth, guesses[:, 0], display_labels=CLASSES, normalize="true", values_format=".2f", cmap="Blues", xticks_rotation=30)
plt.title(f"{run_name}: share of each true context per first guess")
plt.savefig(f"figures/confusion {run_name}.png", bbox_inches="tight")
history = pd.DataFrame(history, columns=["epoch", "training", "validation"]).groupby("epoch").mean()
history.plot(marker="o", xticks=history.index, ylabel="loss (cross-entropy)", title=f"{run_name}: training and validation loss of the network (sound only), mean over the folds")
plt.savefig(f"figures/learning {run_name}.png", bbox_inches="tight")
