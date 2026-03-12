%%writefile cifar_gdsp.py
import os
import torch
import torch.nn as nn
import torchvision.datasets as dsets
import torchvision.transforms as transforms
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from cifar_model import *
from gdsp_module import *
from fusion_module import *

import argparse


parser = argparse.ArgumentParser()

parser.add_argument('--save_dir', default='./cifarmodel/')
parser.add_argument('-l','--layers', default=20, type=int)
parser.add_argument('--epochs', default=120, type=int)
parser.add_argument('-b','--batch-size', default=128, type=int)
parser.add_argument('--lr', default=0.05, type=float)
parser.add_argument('--groups', default=4, type=int)

args, unknown = parser.parse_known_args()

device = torch.device("cuda")


def train(network):

    train_dataset = dsets.CIFAR10(
        root='./dataset',
        train=True,
        download=True,
        transform=transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32,4),
            transforms.ToTensor()
        ])
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True
    )

    test_dataset = dsets.CIFAR10(
        root='./dataset',
        train=False,
        transform=transforms.ToTensor()
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=args.batch_size
    )

    cnn, netname = network

    loadpath = args.save_dir + '/' + netname + '.pkl'
    state_dict, baseacc = torch.load(loadpath)

    cnn.load_state_dict(state_dict)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.SGD(
        cnn.parameters(),
        lr=args.lr,
        momentum=0.9,
        weight_decay=1e-3
    )

    scheduler = CosineAnnealingLR(optimizer, args.epochs)

    group_trainer = GDSPWrapper(
        cnn,
        optimizer,
        criterion,
        reg=2e-3,
        total_steps=len(train_loader)*args.epochs,
        n_groups=args.groups
    )

    bestacc = 0

    bar = tqdm(total=len(train_loader) * args.epochs)

    for epoch in range(args.epochs):

        cnn.train()

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            group_trainer.initialize()

            outputs = cnn(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            group_trainer.after_step(images, labels)

            bar.update()

        scheduler.step()

        cnn.eval()

        correct = 0
        total = 0

        with torch.no_grad():

            for images, labels in test_loader:

                images = images.to(device)

                outputs = cnn(images)

                _, predicted = torch.max(outputs.data,1)

                total += labels.size(0)

                correct += (predicted.cpu()==labels).sum().item()

        acc = 100 * correct / total

        if acc > bestacc:

            bestacc = acc

            torch.save(
                [cnn.state_dict(), bestacc],
                args.save_dir + '/' + netname + '_GDSP.pkl'
            )

    bar.close()

    # Geometric filter fusion
    cnn = merge_filters(cnn)

    torch.save(
        [cnn.state_dict(), bestacc],
        args.save_dir + '/' + netname + '_GDSP_compact.pkl'
    )

    return bestacc


def resnet(layers):
    return CifarResNet(ResNetBasicblock, layers, 10).to(device), "resnet" + str(layers)


if __name__ == "__main__":
    train(resnet(args.layers))