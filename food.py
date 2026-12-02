"""Frozen MobileNet features, a trained food classifier, and cosine retrieval."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from search import nearest
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import Food101
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


def backbone(pretrained):
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    source = mobilenet_v3_small(weights=weights)
    encoder = nn.Sequential(source.features, source.avgpool, nn.Flatten())
    return encoder.eval()


def image_transform(augment=False):
    geometry = [transforms.Resize(256), transforms.CenterCrop(224)]
    if augment:
        geometry = [
            transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(),
        ]
    return transforms.Compose(
        [
            *geometry,
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


def subset(data, limit, seed):
    if limit == 0 or limit >= len(data):
        return data
    order = torch.randperm(len(data), generator=torch.Generator().manual_seed(seed))
    return Subset(data, order[:limit].tolist())


def embed(encoder, dataset):
    outputs, labels = [], []
    with torch.no_grad():
        for inputs, target in DataLoader(dataset, batch_size=24, shuffle=False):
            outputs.append(encoder(inputs))
            labels.append(target)
    if not outputs:
        raise ValueError("dataset is empty")
    return torch.cat(outputs), torch.cat(labels)


def train_head(features, labels, classes, epochs=10):
    if not 1 <= epochs <= 100:
        raise ValueError("epochs must be in 1..100")
    head = nn.Linear(features.shape[1], classes)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.015)
    samples = torch.utils.data.TensorDataset(features, labels)
    for _ in range(epochs):
        for batch, target in DataLoader(samples, batch_size=64, shuffle=True):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(head(batch), target)
            loss.backward()
            optimizer.step()
    return head.eval()


def evaluate(head, features, labels, gallery, gallery_labels, names):
    with torch.inference_mode():
        predicted = head(features).argmax(1).tolist()
    actual = labels.tolist()
    errors = Counter((names[y], names[p]) for y, p in zip(actual, predicted, strict=True) if y != p)
    checked = min(100, len(actual))
    hits = 0
    for i in range(checked):
        hits += any(
            gallery_labels[j].item() == actual[i] for j, _ in nearest(gallery, features[i], 5)
        )
    return {
        "accuracy": sum(y == p for y, p in zip(actual, predicted, strict=True)) / len(actual),
        "test_images": len(actual),
        "gallery_images": len(gallery),
        "retrieval_query_count": checked,
        "same_class_hit_rate_at_5": hits / checked,
        "common_errors": [
            {"actual": actual, "predicted": predicted, "count": count}
            for (actual, predicted), count in errors.most_common(10)
        ],
    }


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    encoder = backbone(pretrained=True)
    full_train = Food101(args.data, split="train", transform=image_transform(True), download=True)
    full_test = Food101(args.data, split="test", transform=image_transform(), download=True)
    names = full_train.classes
    if names != full_test.classes:
        raise ValueError("train and test classes disagree")
    training = subset(full_train, args.train_limit, args.seed)
    testing = subset(full_test, args.test_limit, args.seed + 1)
    train_features, train_targets = embed(encoder, training)
    head = train_head(train_features, train_targets, len(names), args.epochs)
    full_train.transform = image_transform()
    gallery, gallery_targets = embed(encoder, training)
    test_features, test_targets = embed(encoder, testing)
    report = evaluate(head, test_features, test_targets, gallery, gallery_targets, names)
    indexes = training.indices if isinstance(training, Subset) else range(len(training))
    gallery_paths = [
        full_train._image_files[index].relative_to(args.data).as_posix() for index in indexes
    ]
    args.output.mkdir(parents=True, exist_ok=False)
    torch.save(
        {
            "encoder": encoder.state_dict(),
            "head": head.state_dict(),
            "gallery": gallery,
            "gallery_labels": gallery_targets,
            "gallery_paths": gallery_paths,
            "label_names": names,
        },
        args.output / "food.pt",
    )
    report["seed"] = args.seed
    (args.output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, allow_nan=False))


def predict(args):
    bundle = torch.load(args.model, weights_only=True, map_location="cpu")
    encoder = backbone(pretrained=False)
    encoder.load_state_dict(bundle["encoder"])
    names = bundle["label_names"]
    head = nn.Linear(bundle["gallery"].shape[1], len(names))
    head.load_state_dict(bundle["head"])
    with Image.open(args.image) as image:
        value = image_transform()(image.convert("RGB"))
    with torch.inference_mode():
        feature = encoder(value.unsqueeze(0))[0]
        predicted = names[head(feature).argmax().item()]
    neighbors = [
        {
            "gallery_index": index,
            "image": bundle["gallery_paths"][index],
            "category": names[bundle["gallery_labels"][index].item()],
            "cosine_similarity": score,
        }
        for index, score in nearest(bundle["gallery"], feature, args.k)
    ]
    print(json.dumps({"category": predicted, "neighbors": neighbors}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    training = sub.add_parser("train")
    training.add_argument("--data", type=Path, required=True)
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--epochs", type=int, default=10)
    training.add_argument("--train-limit", type=int, default=2020)
    training.add_argument("--test-limit", type=int, default=505)
    inference = sub.add_parser("predict")
    inference.add_argument("--model", type=Path, required=True)
    inference.add_argument("--image", type=Path, required=True)
    inference.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    if args.command == "train":
        if min(args.train_limit, args.test_limit) < 0:
            parser.error("sample limits must be nonnegative")
        train(args)
    else:
        predict(args)


if __name__ == "__main__":
    main()
