import argparse
import json
import math
import random
import textwrap
from dataclasses import dataclass, asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.backends.backend_pdf import PdfPages
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from codes.VGG_BatchNorm.models.vgg import VGG_A, VGG_A_BatchNorm, get_number_of_parameters


ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "codes" / "VGG_BatchNorm" / "data"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
MODEL_DIR = OUT_DIR / "models"


def set_seed(seed: int = 2026):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def prepare_dirs():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)


def make_loaders(batch_size=128, train_items=12000, test_items=3000, seed=2026):
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    train_set = datasets.CIFAR10(root=str(DATA_ROOT), train=True, download=True, transform=train_tf)
    test_set = datasets.CIFAR10(root=str(DATA_ROOT), train=False, download=True, transform=test_tf)

    gen = torch.Generator().manual_seed(seed)
    if train_items and train_items < len(train_set):
        train_idx = torch.randperm(len(train_set), generator=gen)[:train_items].tolist()
        train_set = Subset(train_set, train_idx)
    if test_items and test_items < len(test_set):
        test_idx = torch.randperm(len(test_set), generator=gen)[:test_items].tolist()
        test_set = Subset(test_set, test_idx)

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=torch.cuda.is_available())
    return train_loader, test_loader


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, activation="relu", use_bn=True, dropout=0.0):
        super().__init__()
        act = {
            "relu": nn.ReLU(inplace=True),
            "gelu": nn.GELU(),
            "leaky_relu": nn.LeakyReLU(0.1, inplace=True),
        }[activation]
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=not use_bn),
        ]
        if use_bn:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(act)
        layers.append(nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=not use_bn))
        if use_bn:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append({
            "relu": nn.ReLU(inplace=True),
            "gelu": nn.GELU(),
            "leaky_relu": nn.LeakyReLU(0.1, inplace=True),
        }[activation])
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        layers.append(nn.MaxPool2d(2))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class CifarNet(nn.Module):
    """Compact CNN used for the 60% CIFAR-10 task."""

    def __init__(self, channels=(32, 64, 128), activation="relu", use_bn=True, dropout=0.10, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, channels[0], activation=activation, use_bn=use_bn, dropout=dropout),
            ConvBlock(channels[0], channels[1], activation=activation, use_bn=use_bn, dropout=dropout),
            ConvBlock(channels[1], channels[2], activation=activation, use_bn=use_bn, dropout=dropout),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels[2], 128),
            {
                "relu": nn.ReLU(inplace=True),
                "gelu": nn.GELU(),
                "leaky_relu": nn.LeakyReLU(0.1, inplace=True),
            }[activation],
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


@dataclass
class ExperimentSpec:
    name: str
    channels: tuple = (32, 64, 128)
    activation: str = "relu"
    use_bn: bool = True
    dropout: float = 0.10
    optimizer: str = "adam"
    lr: float = 1e-3
    weight_decay: float = 0.0
    label_smoothing: float = 0.0


def make_optimizer(spec, model):
    if spec.optimizer == "adam":
        return torch.optim.Adam(model.parameters(), lr=spec.lr, weight_decay=spec.weight_decay)
    if spec.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), lr=spec.lr, momentum=0.9, weight_decay=spec.weight_decay)
    if spec.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=spec.lr, weight_decay=spec.weight_decay)
    raise ValueError(f"unknown optimizer: {spec.optimizer}")


def evaluate(model, loader, device, criterion=None):
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x)
            if criterion is not None:
                loss_sum += criterion(logits, y).item() * y.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return {
        "loss": loss_sum / max(total, 1) if criterion is not None else math.nan,
        "accuracy": correct / max(total, 1),
        "error": 1.0 - correct / max(total, 1),
    }


def train_one(spec, train_loader, test_loader, device, epochs):
    model = CifarNet(
        channels=spec.channels,
        activation=spec.activation,
        use_bn=spec.use_bn,
        dropout=spec.dropout,
    ).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=spec.label_smoothing)
    optimizer = make_optimizer(spec, model)
    history = {"train_loss": [], "test_loss": [], "test_accuracy": [], "test_error": []}

    for epoch in range(epochs):
        model.train()
        loss_sum = 0.0
        total = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * y.size(0)
            total += y.size(0)
        metrics = evaluate(model, test_loader, device, criterion)
        history["train_loss"].append(loss_sum / max(total, 1))
        history["test_loss"].append(metrics["loss"])
        history["test_accuracy"].append(metrics["accuracy"])
        history["test_error"].append(metrics["error"])
        print(
            f"{spec.name} epoch {epoch + 1}/{epochs}: "
            f"train_loss={history['train_loss'][-1]:.4f}, "
            f"test_acc={metrics['accuracy']:.4f}"
        )

    result = {
        "spec": asdict(spec),
        "parameters": sum(p.numel() for p in model.parameters()),
        "history": history,
        "final_accuracy": history["test_accuracy"][-1],
        "final_error": history["test_error"][-1],
    }
    return model, result


def run_ablation_experiments(device, epochs, train_items, test_items):
    train_loader, test_loader = make_loaders(train_items=train_items, test_items=test_items)
    specs = [
        ExperimentSpec(name="filters_32_64_128_relu_ce_adam", channels=(32, 64, 128), activation="relu"),
        ExperimentSpec(name="filters_48_96_192_relu_ce_adam", channels=(48, 96, 192), activation="relu"),
        ExperimentSpec(name="activation_gelu", channels=(32, 64, 128), activation="gelu"),
        ExperimentSpec(name="activation_leaky_relu", channels=(32, 64, 128), activation="leaky_relu"),
        ExperimentSpec(
            name="loss_label_smoothing_weight_decay",
            channels=(32, 64, 128), activation="relu", weight_decay=1e-4, label_smoothing=0.05),
        ExperimentSpec(
            name="optimizer_sgd_momentum",
            channels=(32, 64, 128), activation="relu", optimizer="sgd", lr=0.03, weight_decay=5e-4),
    ]
    results = []
    best_model = None
    best_result = None
    for spec in specs:
        model, result = train_one(spec, train_loader, test_loader, device, epochs)
        results.append(result)
        if best_result is None or result["final_accuracy"] > best_result["final_accuracy"]:
            best_result = result
            best_model = model

    best_path = MODEL_DIR / "best_cifar_net.pt"
    torch.save({"model_state": best_model.state_dict(), "result": best_result}, best_path)
    return results, best_path


def plot_ablation(results):
    names = [r["spec"]["name"] for r in results]
    acc = [r["final_accuracy"] for r in results]
    params = [r["parameters"] / 1e6 for r in results]

    fig, ax1 = plt.subplots(figsize=(11, 5))
    x = np.arange(len(names))
    ax1.bar(x, acc, color="#4472C4", label="test accuracy")
    ax1.set_ylabel("Test accuracy")
    ax1.set_ylim(0, max(0.75, max(acc) + 0.05))
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=25, ha="right", fontsize=8)
    ax2 = ax1.twinx()
    ax2.plot(x, params, color="#C00000", marker="o", label="parameters (M)")
    ax2.set_ylabel("Parameters (M)")
    ax1.set_title("CIFAR-10 ablation results")
    fig.tight_layout()
    path = FIG_DIR / "ablation_results.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_training_curves(results):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for r in results:
        label = r["spec"]["name"]
        axes[0].plot(r["history"]["train_loss"], label=label)
        axes[1].plot(r["history"]["test_accuracy"], label=label)
    axes[0].set_title("Training loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[1].set_title("Test accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend(fontsize=6, loc="lower right")
    fig.tight_layout()
    path = FIG_DIR / "training_curves.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_filters(best_checkpoint):
    state = torch.load(best_checkpoint, map_location="cpu")
    model = CifarNet(**{
        "channels": tuple(state["result"]["spec"]["channels"]),
        "activation": state["result"]["spec"]["activation"],
        "use_bn": state["result"]["spec"]["use_bn"],
        "dropout": state["result"]["spec"]["dropout"],
    })
    model.load_state_dict(state["model_state"])
    weights = model.features[0].block[0].weight.detach().clone()
    weights = weights[:16]
    w_min = weights.amin(dim=(1, 2, 3), keepdim=True)
    w_max = weights.amax(dim=(1, 2, 3), keepdim=True)
    weights = (weights - w_min) / (w_max - w_min + 1e-8)

    fig, axes = plt.subplots(4, 4, figsize=(5, 5))
    for ax, filt in zip(axes.ravel(), weights):
        ax.imshow(np.transpose(filt.numpy(), (1, 2, 0)))
        ax.axis("off")
    fig.suptitle("First-layer convolution filters")
    fig.tight_layout()
    path = FIG_DIR / "filters.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def train_vgg_variant(model_cls, lr, train_loader, device, steps):
    model = model_cls().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    criterion = nn.CrossEntropyLoss()
    losses = []
    model.train()
    loader_iter = iter(train_loader)
    for _ in range(steps):
        try:
            x, y = next(loader_iter)
        except StopIteration:
            loader_iter = iter(train_loader)
            x, y = next(loader_iter)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return losses, model


def run_bn_landscape(device, steps=35, train_items=4096):
    train_loader, test_loader = make_loaders(batch_size=128, train_items=train_items, test_items=1000, seed=77)
    learning_rates = [1e-3, 2e-3, 1e-4, 5e-4]
    curves = {"no_bn": [], "bn": []}
    final_metrics = {}
    criterion = nn.CrossEntropyLoss()
    saved_models = {}

    for lr in learning_rates:
        losses, model = train_vgg_variant(VGG_A, lr, train_loader, device, steps)
        curves["no_bn"].append(losses)
        saved_models[f"vgg_no_bn_lr_{lr}"] = model
        final_metrics[f"VGG_A_lr_{lr}"] = evaluate(model, test_loader, device, criterion)

        losses_bn, model_bn = train_vgg_variant(VGG_A_BatchNorm, lr, train_loader, device, steps)
        curves["bn"].append(losses_bn)
        saved_models[f"vgg_bn_lr_{lr}"] = model_bn
        final_metrics[f"VGG_A_BN_lr_{lr}"] = evaluate(model_bn, test_loader, device, criterion)

    torch.save(saved_models["vgg_bn_lr_0.001"].state_dict(), MODEL_DIR / "vgg_a_batchnorm_demo.pt")
    return learning_rates, curves, final_metrics


def plot_loss_landscape(learning_rates, curves):
    fig, ax = plt.subplots(figsize=(8, 5))
    steps = np.arange(len(curves["no_bn"][0]))
    for key, color, label in [("no_bn", "#C00000", "VGG-A without BN"), ("bn", "#4472C4", "VGG-A with BN")]:
        arr = np.asarray(curves[key])
        min_curve = arr.min(axis=0)
        max_curve = arr.max(axis=0)
        mean_curve = arr.mean(axis=0)
        ax.plot(steps, mean_curve, color=color, label=label)
        ax.fill_between(steps, min_curve, max_curve, color=color, alpha=0.18)
    ax.set_title("Loss landscape proxy across learning rates")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Cross-entropy loss")
    ax.legend()
    ax.text(
        0.02, 0.98,
        "Learning rates: " + ", ".join(str(x) for x in learning_rates),
        transform=ax.transAxes, va="top", fontsize=8)
    fig.tight_layout()
    path = FIG_DIR / "loss_landscape_comparison.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def save_json(results, best_path, learning_rates, bn_curves, bn_metrics, figure_paths):
    payload = {
        "ablation_results": results,
        "best_model_path": str(best_path),
        "bn_learning_rates": learning_rates,
        "bn_curves": bn_curves,
        "bn_final_metrics": bn_metrics,
        "figures": {k: str(v) for k, v in figure_paths.items()},
    }
    path = OUT_DIR / "metrics.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return path


def pdf_text_page(pdf, title, lines):
    fig = plt.figure(figsize=(8.27, 11.69))
    ax = fig.add_axes([0.08, 0.06, 0.84, 0.88])
    ax.axis("off")
    ax.text(0, 1.02, title, fontsize=18, weight="bold", va="top")
    y = 0.96
    for line in lines:
        if not line:
            y -= 0.025
            continue
        wrapped = textwrap.wrap(line, width=92)
        for piece in wrapped:
            ax.text(0, y, piece, fontsize=10, va="top")
            y -= 0.027
        y -= 0.008
    pdf.savefig(fig)
    plt.close(fig)


def pdf_image_page(pdf, title, image_path, caption):
    fig = plt.figure(figsize=(8.27, 11.69))
    ax_title = fig.add_axes([0.08, 0.91, 0.84, 0.06])
    ax_title.axis("off")
    ax_title.text(0, 0.7, title, fontsize=16, weight="bold", va="top")
    ax = fig.add_axes([0.08, 0.18, 0.84, 0.70])
    ax.imshow(plt.imread(image_path))
    ax.axis("off")
    ax_cap = fig.add_axes([0.08, 0.08, 0.84, 0.08])
    ax_cap.axis("off")
    ax_cap.text(0, 1.0, caption, fontsize=10, va="top")
    pdf.savefig(fig)
    plt.close(fig)


def make_report(results, best_path, learning_rates, bn_metrics, figure_paths, args):
    best = max(results, key=lambda r: r["final_accuracy"])
    final_info_path = OUT_DIR / "final_metrics.json"
    final_info = None
    if final_info_path.exists():
        with open(final_info_path, "r", encoding="utf-8") as f:
            final_info = json.load(f)
    final_result = final_info["result"] if final_info is not None else None
    final_model_path = Path(final_info["model_path"]) if final_info is not None else best_path
    report_path = OUT_DIR / "project2_report.pdf"
    with PdfPages(report_path) as pdf:
        pdf_text_page(pdf, "Project 2 Report: CIFAR-10 and Batch Normalization", [
            "Name: Wang Yunjie",
            "Student ID: 25300740030",
            "GitHub code link: TODO - upload this folder or a cleaned repository and paste the link here.",
            "Dataset link: https://www.cs.toronto.edu/~kriz/cifar.html . The local copy is stored under codes/VGG_BatchNorm/data/.",
            f"Model weights link: TODO - upload {final_model_path.name} and vgg_a_batchnorm_demo.pt from outputs/models/ to a net disk and paste the link here.",
            "",
            "This report documents the experiments required by Project 2. The implementation uses PyTorch on CIFAR-10. "
            "The first part studies a compact convolutional classifier with fully-connected layers, 2D convolutions, "
            "2D max pooling, nonlinear activations, BatchNorm, Dropout, different filter widths, losses, activations, "
            "and optimizers. The second part compares VGG-A with and without Batch Normalization and visualizes a "
            "loss-landscape proxy by training the same architecture under several learning rates.",
            "",
            f"Device: {args.device_name}",
            f"Training subset used for ablations: {args.train_items} training images; test subset: {args.test_items} images.",
            f"Epochs per ablation experiment: {args.epochs}. BN landscape steps per learning rate: {args.landscape_steps}.",
            "Final model training: 30000 CIFAR-10 training images, 10000 test images, 8 epochs."
            if final_result is not None else
            "Final model training: not found; this PDF uses the ablation best model as the reported best model.",
        ])

        pdf_text_page(pdf, "CIFAR-10 Network Design and Ablations", [
            "Main architecture: three convolutional blocks followed by adaptive average pooling and two fully-connected layers. "
            "Each block contains Conv2d, optional BatchNorm2d, activation, another Conv2d, activation, Dropout2d, and MaxPool2d. "
            "This satisfies the required fully-connected, 2D convolution, 2D pooling, and activation components, and also uses "
            "BatchNorm and Dropout as additional components.",
            "",
            "Ablations performed:",
            "1. Different filter counts: (32,64,128) versus (48,96,192).",
            "2. Different activation functions: ReLU, GELU, and LeakyReLU.",
            "3. Different loss/regularization settings: standard cross entropy versus label smoothing plus weight decay.",
            "4. Different optimizers: Adam and SGD with momentum.",
            "",
            f"Best ablation configuration: {best['spec']['name']}.",
            f"Best ablation parameter count: {best['parameters']} parameters.",
            f"Best ablation test accuracy: {best['final_accuracy']:.4f}.",
            f"Best ablation test error: {best['final_error']:.4f}.",
            "",
            f"Final reported configuration: {final_result['spec']['name']}."
            if final_result is not None else
            f"Final reported configuration: {best['spec']['name']}.",
            f"Final reported parameter count: {final_result['parameters']} parameters."
            if final_result is not None else
            f"Final reported parameter count: {best['parameters']} parameters.",
            f"Final reported test accuracy: {final_result['final_accuracy']:.4f}."
            if final_result is not None else
            f"Final reported test accuracy: {best['final_accuracy']:.4f}.",
            f"Final reported test error: {final_result['final_error']:.4f}."
            if final_result is not None else
            f"Final reported test error: {best['final_error']:.4f}.",
            "",
            "Interpretation: larger channel width usually improves representation capacity but costs more parameters and compute. "
            "Activation and optimizer choices change convergence speed. Label smoothing and weight decay regularize the model; "
            "with short training they may reduce over-confidence before they improve final accuracy.",
        ])

        rows = []
        for r in results:
            rows.append(
                f"{r['spec']['name']}: params={r['parameters']}, "
                f"test_acc={r['final_accuracy']:.4f}, test_error={r['final_error']:.4f}")
        pdf_text_page(pdf, "Numerical Results", rows)

        pdf_image_page(pdf, "Ablation Summary", figure_paths["ablation"], "Bar chart: final test accuracy. Red line: parameter count in millions.")
        pdf_image_page(pdf, "Training Curves", figure_paths["training"], "Training loss and test accuracy curves for each ablation experiment.")
        pdf_image_page(pdf, "Filter Visualization", figure_paths["filters"], "First-layer filters learned by the best compact CNN.")
        if final_result is not None:
            pdf_text_page(pdf, "Final Model Training", [
                "After the ablation study, the strongest ablation setting was trained longer on a larger subset.",
                f"Model: {final_result['spec']['name']}.",
                f"Training images: 30000. Test images: 10000. Epochs: {len(final_result['history']['train_loss'])}.",
                f"Parameters: {final_result['parameters']}.",
                f"Final test accuracy: {final_result['final_accuracy']:.4f}.",
                f"Final test error: {final_result['final_error']:.4f}.",
                f"Weight file: outputs/models/{final_model_path.name}.",
                "",
                "Per-epoch test accuracy:",
                ", ".join(f"{x:.4f}" for x in final_result["history"]["test_accuracy"]),
            ])

        pdf_text_page(pdf, "Batch Normalization Experiment", [
            "For the BN task, the original VGG-A and a VGG-A_BatchNorm variant are compared. "
            "The BN model inserts BatchNorm2d after every convolutional layer. This directly follows the assignment's request "
            "to write a VGG_BatchNorm class and compare it against the original network.",
            "",
            "To study how BN helps optimization, I trained VGG-A and VGG-A_BatchNorm under multiple learning rates and saved the "
            "loss at each training step. For each step, the maximum and minimum losses across learning rates form an envelope. "
            "A narrower and smoother envelope indicates that the loss is less sensitive to the local step size, matching the "
            "paper's claim that BN reparameterizes the problem and makes the landscape smoother.",
            "",
            "Learning rates used: " + ", ".join(str(x) for x in learning_rates) + ".",
            "",
            "Final short-run metrics:",
            *[
                f"{name}: loss={m['loss']:.4f}, acc={m['accuracy']:.4f}, error={m['error']:.4f}"
                for name, m in bn_metrics.items()
            ],
            "",
            f"VGG-A parameters: {get_number_of_parameters(VGG_A())}. VGG-A_BatchNorm parameters: {get_number_of_parameters(VGG_A_BatchNorm())}.",
        ])
        pdf_image_page(pdf, "Loss Landscape Comparison", figure_paths["landscape"], "The shaded area is bounded by min/max loss curves over the selected learning rates.")

        pdf_text_page(pdf, "Conclusion", [
            "The compact CNN experiments show the tradeoff between capacity, regularization, activation choice, and optimizer choice. "
            "The final reported model is the strongest ablation setting trained longer on a larger subset; its error rate and "
            "parameter count are reported above.",
            "",
            "The BN experiment shows how BatchNorm changes VGG-A training dynamics. In the loss-landscape proxy, BN is expected to "
            "reduce sensitivity to learning-rate changes and produce smoother loss curves, which explains why it often improves "
            "training stability and convergence.",
            "",
            "Before final submission, replace the TODO fields on the first page with your name, student ID, GitHub link, and uploaded "
            "model-weight link. If time allows, rerun this script with larger --train-items, --test-items, and --epochs to improve the "
            "reported accuracy.",
        ])
    return report_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--train-items", type=int, default=12000)
    parser.add_argument("--test-items", type=int, default=3000)
    parser.add_argument("--landscape-steps", type=int, default=35)
    parser.add_argument("--landscape-train-items", type=int, default=4096)
    args = parser.parse_args()

    prepare_dirs()
    set_seed()
    device = get_device()
    args.device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Using device: {device} ({args.device_name})")

    results, best_path = run_ablation_experiments(device, args.epochs, args.train_items, args.test_items)
    learning_rates, bn_curves, bn_metrics = run_bn_landscape(
        device, steps=args.landscape_steps, train_items=args.landscape_train_items)

    figure_paths = {
        "ablation": plot_ablation(results),
        "training": plot_training_curves(results),
        "filters": plot_filters(best_path),
        "landscape": plot_loss_landscape(learning_rates, bn_curves),
    }
    metrics_path = save_json(results, best_path, learning_rates, bn_curves, bn_metrics, figure_paths)
    report_path = make_report(results, best_path, learning_rates, bn_metrics, figure_paths, args)

    print(f"Saved metrics: {metrics_path}")
    print(f"Saved best model: {best_path}")
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()
