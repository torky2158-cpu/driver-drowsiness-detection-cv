import sys

sys.dont_write_bytecode = True

import argparse
import csv
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

import vision as cv

DATA = r"F:\Study\Computer_Vision\Project\NTHU-DDD"
CACHE = cv.ROOT / "cache"
OUTPUT = cv.ROOT / "outputs"
CHECKPOINT = OUTPUT / "best_model.pt"
THRESHOLDS = OUTPUT / "thresholds.json"
LABELS = ("notdrowsy", "drowsy")
FIELDS = ("path", "label", "subject", "ear", "mar", "opening")
mesh = None


def build_model(pretrained=True):
    # MobileNetV3-Small with a single output: the probability of "drowsy"
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, 1)
    return model


def build_transform(train=False):
    steps = [transforms.Resize((160, 160))]
    if train:
        # Strong geometric augmentation so the model relies less on head pose and the exact face position
        steps = [transforms.RandomResizedCrop(160, scale=(0.6, 1.0), ratio=(0.85, 1.15)),
                 transforms.RandomHorizontalFlip(),
                 transforms.RandomAffine(15, translate=(0.1, 0.15), scale=(0.9, 1.1)),
                 transforms.RandomPerspective(0.25, p=0.3),
                 transforms.ColorJitter(0.5, 0.4, 0.3, 0.05), transforms.RandomGrayscale(0.25),
                 transforms.RandomApply([transforms.GaussianBlur(3)], p=0.2)]
    return transforms.Compose(steps + [transforms.ToTensor(),
                                       transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])


class Faces(Dataset):
    def __init__(self, rows, train=False):
        self.rows = rows
        self.transform = build_transform(train)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(CACHE / row["path"]) as image:
            return self.transform(image.convert("RGB")), float(row["label"])


def init_worker():
    global mesh
    cv2.setNumThreads(1)
    mesh = cv.FaceMesh()


def process(task):
    # Preprocessing of one image: night enhancement, face landmarks, face crop and the CV measurements
    source, relative, label, subject = task
    frame = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return None
    if cv.brightness(frame) < 70:
        frame = cv.enhance_night(frame)
    points = mesh.detect(frame)
    if points is None:
        return None
    crop = cv.crop_face(frame, points)
    mouth = cv.mouth_analysis(frame, points)
    if crop is None or mouth is None:
        return None
    cv2.imencode(".jpg", crop)[1].tofile(str(CACHE / relative))
    return dict(zip(FIELDS, (relative, label, subject, cv.ear(points), cv.mar(points), mouth["opening"])))


def prepare(root, max_samples, workers, rebuild):
    table = CACHE / f"features_{max_samples or 'all'}.csv"
    if not table.exists() or rebuild:
        files = [p for p in sorted(Path(root).rglob("*"))
                 if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"} and p.parent.name.lower() in LABELS]
        if not files:
            raise SystemExit(f"No images found under {root}")
        if max_samples and max_samples < len(files):
            files = random.Random(42).sample(files, max_samples)
        (CACHE / "crops").mkdir(parents=True, exist_ok=True)
        tasks = [(str(p), "crops/" + "__".join(p.relative_to(root).with_suffix("").parts) + ".jpg",
                  LABELS.index(p.parent.name.lower()), p.stem.split("_")[0]) for p in files]
        cv.FaceMesh()
        rows = []
        with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
            for index, row in enumerate(pool.map(process, tasks, chunksize=16), 1):
                if row:
                    rows.append(row)
                if index % 500 == 0 or index == len(tasks):
                    print(f"prepared {index}/{len(tasks)}, no face in {index - len(rows)}", flush=True)
        with table.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    with table.open(encoding="utf-8") as handle:
        return [{**r, "label": int(r["label"]), "ear": float(r["ear"]), "mar": float(r["mar"]),
                 "opening": float(r["opening"])} for r in csv.DictReader(handle)]


def add_ratio(rows):
    # Simulates the live calibration: each driver's EAR is divided by his own open-eye EAR
    for subject in {r["subject"] for r in rows}:
        alert = [r["ear"] for r in rows if r["subject"] == subject and r["label"] == 0]
        baseline = float(np.percentile(alert, 70)) if alert else 1.0
        for r in rows:
            if r["subject"] == subject:
                r["ratio"] = r["ear"] / baseline


def calibrate_scores(rows, scores):
    # Same idea for the CNN: subtract the driver's typical score on alert frames
    adjusted = np.zeros(len(scores))
    for subject in {r["subject"] for r in rows}:
        mask = np.array([r["subject"] == subject for r in rows])
        alert = np.array([r["label"] == 0 for r in rows]) & mask
        base = min(float(np.median(scores[alert])) if alert.any() else 0.0, 0.9)
        adjusted[mask] = np.clip((scores[mask] - base) / (1 - base), 0, 1)
    return adjusted


def metrics(labels, predictions):
    matrix = np.zeros((2, 2), dtype=int)
    for truth, guess in zip(labels, predictions):
        matrix[truth, int(guess)] += 1
    tn, fp, fn, tp = matrix.ravel()
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"accuracy": float((tp + tn) / max(matrix.sum(), 1)),
            "balanced": float((recall + tn / max(tn + fp, 1)) / 2),
            "precision": float(precision), "recall": float(recall),
            "f1": float(2 * precision * recall / max(precision + recall, 1e-9)),
            "matrix": matrix.tolist()}


def cv_predict(rows, limits, calibrated):
    # Frame-level CV rule: eyes closed, or a wide-open mouth with a real dark opening
    key = "ratio" if calibrated else "ear"
    values = np.array([(r[key], r["mar"], r["opening"]) for r in rows])
    return (values[:, 0] < limits["ear"]) | ((values[:, 1] > limits["mar"]) & (values[:, 2] >= limits["opening"]))


def tune_cv(rows, calibrated):
    # Grid search of the CV thresholds on the training drivers only
    labels = [r["label"] for r in rows]
    ear_values = np.arange(0.5, 0.96, 0.05) if calibrated else np.arange(0.12, 0.31, 0.01)
    candidates = ({"ear": float(e), "mar": float(m), "opening": o}
                  for e in ear_values for m in np.arange(0.3, 0.76, 0.05) for o in (0.0, 0.02, 0.05, 0.1))
    return max(candidates, key=lambda c: metrics(labels, cv_predict(rows, c, calibrated))["balanced"])


def tune_blend(labels, scores, flags):
    # Weighted mix of the CNN score and the CV decision, tuned on the validation driver
    options = ((w, c) for w in np.arange(0, 1.01, 0.1) for c in np.arange(0.2, 0.81, 0.05))
    return max(options, key=lambda o: metrics(labels, o[0] * scores + (1 - o[0]) * flags >= o[1])["balanced"])


def run_epoch(model, loader, criterion, device, optimizer=None, frozen=False):
    model.train(optimizer is not None)
    if frozen:
        model.features.eval()
    scores = []
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        with torch.set_grad_enabled(optimizer is not None):
            logits = model(images).squeeze(1)
            if optimizer:
                optimizer.zero_grad()
                # Label smoothing keeps the model from becoming over-confident
                criterion(logits, targets * 0.9 + 0.05).backward()
                optimizer.step()
        scores.extend(torch.sigmoid(logits.detach()).cpu().tolist())
    return np.array(scores)


def plot_matrix(matrix, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(4.5, 4))
    axis.imshow(matrix, cmap="Blues")
    axis.set_xticks([0, 1], LABELS)
    axis.set_yticks([0, 1], LABELS)
    axis.set(xlabel="Predicted", ylabel="Actual", title=title)
    peak = np.max(matrix)
    for (row, column), value in np.ndenumerate(matrix):
        axis.text(column, row, value, ha="center", va="center", color="white" if value > peak / 2 else "black")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DATA)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--val-subject", default="005")
    parser.add_argument("--test-subject", default="006")
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    cores = os.cpu_count() or 2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(max(1, cores // 2))
    OUTPUT.mkdir(exist_ok=True)
    print("device:", device)

    rows = prepare(args.data, args.max_samples, cores, args.rebuild)
    add_ratio(rows)
    held = {args.val_subject, args.test_subject}
    splits = {"train": [r for r in rows if r["subject"] not in held],
              "val": [r for r in rows if r["subject"] == args.val_subject],
              "test": [r for r in rows if r["subject"] == args.test_subject]}
    for name, part in splits.items():
        print(f"{name}: {len(part)} images, {sum(r['label'] for r in part)} drowsy")
        if len({r["label"] for r in part}) < 2:
            raise SystemExit(f"{name} needs both classes")

    limits = {"raw": tune_cv(splits["train"], False), "calibrated": tune_cv(splits["train"], True)}
    THRESHOLDS.write_text(json.dumps(limits, indent=2), encoding="utf-8")
    print("CV thresholds:", {m: {k: round(v, 3) for k, v in t.items()} for m, t in limits.items()})

    loaders = {name: DataLoader(Faces(part, name == "train"), args.batch_size, shuffle=name == "train",
                                num_workers=args.workers, persistent_workers=args.workers > 0,
                                pin_memory=device.type == "cuda")
               for name, part in splits.items()}
    labels = {name: [r["label"] for r in part] for name, part in splits.items()}
    model = build_model(not args.no_pretrained).to(device)
    drowsy = sum(labels["train"])
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(labels["train"]) - drowsy) / drowsy, device=device))
    # A small learning rate for the pretrained backbone and a larger one for the new output layer
    optimizer = torch.optim.AdamW([{"params": model.features.parameters(), "lr": 1e-4},
                                   {"params": model.classifier.parameters(), "lr": 1e-3}], weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best, stale = -1.0, 0
    for epoch in range(1, args.epochs + 1):
        frozen = epoch == 1 and not args.no_pretrained
        model.features.requires_grad_(not frozen)
        run_epoch(model, loaders["train"], criterion, device, optimizer, frozen)
        result = metrics(labels["val"], run_epoch(model, loaders["val"], criterion, device) >= 0.5)
        scheduler.step()
        print(f"epoch {epoch}: val acc {result['accuracy']:.3f} precision {result['precision']:.3f} "
              f"recall {result['recall']:.3f} f1 {result['f1']:.3f}", flush=True)
        if result["balanced"] > best:
            best, stale = result["balanced"], 0
            torch.save(model.state_dict(), CHECKPOINT)
        else:
            stale += 1
            if stale == 3:
                break

    model.load_state_dict(torch.load(CHECKPOINT, map_location=device, weights_only=True))
    raw = {n: run_epoch(model, loaders[n], criterion, device) for n in ("val", "test")}
    methods = {}
    for mode, calibrated in (("raw", False), ("calibrated", True)):
        scores = {n: calibrate_scores(splits[n], raw[n]) if calibrated else raw[n] for n in raw}
        flags = {n: cv_predict(splits[n], limits[mode], calibrated).astype(float) for n in raw}
        weight, cut = tune_blend(labels["val"], scores["val"], flags["val"])
        suffix = " (calibrated)" if calibrated else ""
        methods["CV only" + suffix] = flags["test"] >= 0.5
        methods["CNN only" + suffix] = scores["test"] >= (0.5 if not calibrated else 0.3)
        methods["CV + CNN" + suffix] = weight * scores["test"] + (1 - weight) * flags["test"] >= cut

    report = []
    print(f"\nTest subject {args.test_subject}\nmethod                       acc   precision recall    f1")
    for name, predictions in methods.items():
        result = metrics(labels["test"], predictions)
        print(f"{name:<27} {result['accuracy']:.3f}   {result['precision']:.3f}    {result['recall']:.3f}  {result['f1']:.3f}")
        safe = name.replace(" ", "").replace("+", "_").replace("(", "_").replace(")", "")
        plot_matrix(result.pop("matrix"), name, OUTPUT / f"confusion_{safe}.png")
        result.pop("balanced")
        report.append({"method": name, **result})
    with (OUTPUT / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, report[0].keys())
        writer.writeheader()
        writer.writerows(report)


if __name__ == "__main__":
    main()
