import random
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

CLASSES = ["Biting", "Feeding", "Fighting", "Mating protest", "Sleeping"]
WEIGHTS = "https://zenodo.org/records/3987831/files/Cnn10_mAP=0.380.pth?download=1"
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


class Block(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.conv1 = nn.Conv2d(inputs, outputs, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(outputs)
        self.conv2 = nn.Conv2d(outputs, outputs, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(outputs)

    def forward(self, features):
        features = self.bn1(self.conv1(features)).relu()
        features = self.bn2(self.conv2(features)).relu()
        return nn.functional.avg_pool2d(features, 2)


class Cnn10(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_block1 = Block(1, 64)
        self.conv_block2 = Block(64, 128)
        self.conv_block3 = Block(128, 256)
        self.conv_block4 = Block(256, 512)
        self.fc1 = nn.Linear(512, 512)
        self.fc = nn.Linear(512, len(CLASSES))

    def forward(self, features):
        features = self.conv_block4(self.conv_block3(self.conv_block2(self.conv_block1(features))))
        features = features.mean(3)
        features = features.max(2).values + features.mean(2)
        return self.fc(self.fc1(features).relu())


def run(images):
    images = images.to(device).float() / 40 + 1
    return model(images[:, None].transpose(2, 3))


def predict(data):
    model.eval()
    truth, guesses = [], []
    with torch.no_grad():
        for images, target, hour in data:
            truth += target.tolist()
            guesses += (run(images).softmax(1).cpu() * clock[hour]).topk(2).indices.tolist()
    return np.array(truth), np.array(guesses)


def accuracy(truth, guesses, n):
    return (truth[:, None] == guesses[:, :n]).any(1).mean()


folds = [-1] if "test" in sys.argv else range(5)
all_truth, all_guesses = [], []
for fold in folds:
    name = "test days" if fold == -1 else f"fold {fold + 1}"
    rows = (y.fold >= 0) & (y.fold != fold)
    train = loader(rows, True)
    val = loader(y.fold == fold, False)
    clock = pd.crosstab(y.hour[rows], y.label[rows]) + 1
    clock = torch.tensor((clock / clock.sum()).to_numpy())
    model = Cnn10()
    model.load_state_dict(torch.hub.load_state_dict_from_url(WEIGHTS, map_location="cpu")["model"], strict=False)
    model.to(device)
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)

    for epoch in range(4):
        model.train()
        for images, target, _ in train:
            loss = loss_function(run(blank_strips(images)), target.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()
        truth, guesses = predict(train)
        print(f"{name}, epoch {epoch + 1}: train accuracy {accuracy(truth, guesses, 1):.3f}", end=", ")
        truth, guesses = predict(val)
        print(f"held-out accuracy {accuracy(truth, guesses, 1):.3f}, within two guesses {accuracy(truth, guesses, 2):.3f}", flush=True)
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
