#!/usr/bin/env python3
"""Train BoundaryGraph-UNet from scratch on CPU and write a valid DERMA ZIP.

BoundaryGraph-UNet uses residual encoder/decoder blocks, attention-gated skip
connections, and learned eight-neighbour graph attention at the bottleneck.
It trains on the complete public training partition only: no test labels,
external weights, or network access are used.
"""
from __future__ import annotations

import argparse
import copy
import io
import json
import os
from pathlib import Path
import platform
import random
import time
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from competition.task import BENCHMARK_ID, load_manifest, validate_submission


def letterbox(image, size=256, *, mask=False):
    """Aspect-preserving resize; categorical targets use nearest interpolation."""
    width, height = image.size
    scale = min(size / width, size / height)
    new_width = max(1, min(size, round(width * scale)))
    new_height = max(1, min(size, round(height * scale)))
    interpolation = Image.Resampling.NEAREST if mask else Image.Resampling.BILINEAR
    resized = image.resize((new_width, new_height), interpolation)
    canvas = Image.new("L" if mask else "RGB", (size, size), 0)
    left, top = (size - new_width) // 2, (size - new_height) // 2
    canvas.paste(resized, (left, top))
    return np.asarray(canvas).copy(), (left, top, new_width, new_height)


def build_boundary_graph_unet(torch):
    """Residual U-Net with learned local graph attention over feature-map nodes."""
    nn = torch.nn
    functional = torch.nn.functional

    def norm(channels):
        # All channel counts are divisible by eight, so GroupNorm is stable at batch size one.
        return nn.GroupNorm(8, channels)

    class ResidualBlock(nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()
            self.first = nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                                       norm(out_channels), nn.SiLU(inplace=True))
            self.second = nn.Sequential(nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                                        norm(out_channels))
            self.skip = (nn.Identity() if in_channels == out_channels else
                         nn.Conv2d(in_channels, out_channels, 1, bias=False))
            self.activation = nn.SiLU(inplace=True)

        def forward(self, x):
            return self.activation(self.second(self.first(x)) + self.skip(x))

    class EightNeighbourGraphAttention(nn.Module):
        """Attention message passing over the valid eight-neighbour pixel graph."""
        def __init__(self, channels):
            super().__init__()
            reduced = max(8, channels // 4)
            self.query = nn.Conv2d(channels, reduced, 1, bias=False)
            self.key = nn.Conv2d(channels, reduced, 1, bias=False)
            self.value = nn.Conv2d(channels, channels, 1, bias=False)
            self.output = nn.Conv2d(channels, channels, 1, bias=False)
            self.norm = norm(channels)
            self.scale = reduced ** -0.5

        @staticmethod
        def _shift(x, dy, dx):
            """Move features by one pixel and mark valid source positions."""
            height, width = x.shape[-2:]
            padded = functional.pad(x, (1, 1, 1, 1))
            y0, x0 = 1 - dy, 1 - dx
            shifted = padded[:, :, y0:y0 + height, x0:x0 + width]
            valid = x.new_ones((1, 1, height, width))
            valid = functional.pad(valid, (1, 1, 1, 1))[:, :, y0:y0 + height, x0:x0 + width]
            return shifted, valid

        def forward(self, x):
            q, k, v = self.query(x), self.key(x), self.value(x)
            keys, values, valids = [], [], []
            for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1),
                           (0, 1), (1, -1), (1, 0), (1, 1)):
                shifted_k, valid = self._shift(k, dy, dx)
                shifted_v, _ = self._shift(v, dy, dx)
                keys.append(shifted_k)
                values.append(shifted_v)
                valids.append(valid)
            keys = torch.stack(keys, dim=2)
            values = torch.stack(values, dim=2)
            valid = torch.stack(valids, dim=2)
            logits = (q.unsqueeze(2) * keys).sum(dim=1, keepdim=True) * self.scale
            attention = functional.softmax(logits.masked_fill(valid == 0, -1e4), dim=2)
            message = (attention * values).sum(dim=2)
            return functional.silu(self.norm(x + self.output(message)), inplace=True)

    class AttentionGate(nn.Module):
        def __init__(self, skip_channels, decoder_channels):
            super().__init__()
            self.skip = nn.Conv2d(skip_channels, skip_channels, 1, bias=False)
            self.gate = nn.Conv2d(decoder_channels, skip_channels, 1, bias=False)
            self.mask = nn.Sequential(nn.SiLU(inplace=True), nn.Conv2d(skip_channels, 1, 1), nn.Sigmoid())

        def forward(self, skip, decoder):
            decoder = functional.interpolate(decoder, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            return skip * self.mask(self.skip(skip) + self.gate(decoder))

    class BoundaryGraphUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc1 = ResidualBlock(3, 16)
            self.enc2 = ResidualBlock(16, 32)
            self.enc3 = ResidualBlock(32, 64)
            self.center = ResidualBlock(64, 96)
            self.graph1 = EightNeighbourGraphAttention(96)
            self.graph2 = EightNeighbourGraphAttention(96)
            self.gate3, self.gate2, self.gate1 = AttentionGate(64, 96), AttentionGate(32, 64), AttentionGate(16, 32)
            self.dec3 = ResidualBlock(96 + 64, 64)
            self.dec2 = ResidualBlock(64 + 32, 32)
            self.dec1 = ResidualBlock(32 + 16, 16)
            self.out = nn.Conv2d(16, 1, 1)
            self.pool = nn.MaxPool2d(2)

        def forward(self, x):
            a = self.enc1(x)
            b = self.enc2(self.pool(a))
            c = self.enc3(self.pool(b))
            d = self.graph2(self.graph1(self.center(self.pool(c))))
            d = self.dec3(torch.cat([functional.interpolate(d, size=c.shape[-2:], mode="bilinear", align_corners=False), self.gate3(c, d)], dim=1))
            d = self.dec2(torch.cat([functional.interpolate(d, size=b.shape[-2:], mode="bilinear", align_corners=False), self.gate2(b, d)], dim=1))
            d = self.dec1(torch.cat([functional.interpolate(d, size=a.shape[-2:], mode="bilinear", align_corners=False), self.gate1(a, d)], dim=1))
            return self.out(d)

    return BoundaryGraphUNet()

def _resolve_data(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Manifest path escapes public data directory")
    return path


def save_plot(path, title, series, y_label):
    """Save a compact PNG line chart without adding a plotting dependency."""
    width, height, margin = 1000, 560, 80
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    all_values = [value for _, values, _ in series for value in values]
    if not all_values:
        return
    lower, upper = min(all_values), max(all_values)
    padding = max((upper - lower) * 0.08, 0.02)
    lower, upper = lower - padding, upper + padding
    draw.text((margin, 22), title, fill="#172b4d", font=font)
    draw.line((margin, height - margin, width - margin, height - margin), fill="#64748b", width=2)
    draw.line((margin, margin, margin, height - margin), fill="#64748b", width=2)
    for tick in range(5):
        y = margin + (height - margin * 2) * tick / 4
        value = upper - (upper - lower) * tick / 4
        draw.line((margin, y, width - margin, y), fill="#e2e8f0", width=1)
        draw.text((8, y - 5), f"{value:.3f}", fill="#475569", font=font)
    maximum_length = max(len(values) for _, values, _ in series)
    for series_index, (label, values, color) in enumerate(series):
        points = []
        for index, value in enumerate(values):
            x = margin if maximum_length == 1 else margin + (width - 2 * margin) * index / (maximum_length - 1)
            y = margin + (upper - value) * (height - 2 * margin) / (upper - lower)
            points.append((x, y))
        if len(points) == 1:
            draw.ellipse((points[0][0] - 3, points[0][1] - 3, points[0][0] + 3, points[0][1] + 3), fill=color)
        else:
            draw.line(points, fill=color, width=3)
        legend_x = width - margin - 190
        legend_y = 25 + series_index * 22
        draw.line((legend_x, legend_y + 7, legend_x + 24, legend_y + 7), fill=color, width=3)
        draw.text((legend_x + 31, legend_y), label, fill="#334155", font=font)
    draw.text((width // 2 - 40, height - 34), "Epoch", fill="#475569", font=font)
    draw.text((12, height // 2), y_label, fill="#475569", font=font)
    image.save(path, format="PNG", optimize=True)


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/public"))
    parser.add_argument("--output", type=Path, default=Path("outputs/predictions.zip"))
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--input-size", type=int, default=288)
    parser.add_argument("--max-seconds", type=int, default=10800)
    parser.add_argument("--threshold", type=float, default=None,
                        help="Optional fixed mask threshold; otherwise select it by validation F1")
    parser.add_argument("--validation-fraction", type=float, default=0.10)
    parser.add_argument("--model-output", type=Path, default=None,
                        help="Best validation-F1 checkpoint (default: beside --output)")
    parser.add_argument("--tta", action="store_true", help="Use horizontal-flip test-time averaging")
    args = parser.parse_args()
    if not (1 <= args.threads <= 4 and args.epochs >= 1 and args.batch_size >= 1
            and 64 <= args.input_size <= 512 and args.input_size % 8 == 0
            and 1 <= args.max_seconds <= 10800 and 0.05 <= args.validation_fraction <= 0.30
            and (args.threshold is None or 0.05 <= args.threshold <= 0.95)):
        parser.error("Use threads1..4, epochs/batch-size>=1, input-size64..512 divisible by8, max-seconds1..10800")
    if args.output.exists():
        parser.error("Output exists; choose a fresh path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    runtime_path = args.output.with_suffix(".runtime.json")
    if runtime_path.exists():
        parser.error("Runtime log exists; choose a fresh output path")
    model_path = args.model_output or args.output.with_name(args.output.stem + "_best.pt")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    if model_path.exists():
        parser.error("Model checkpoint exists; choose a fresh --model-output")
    loss_plot_path = args.output.with_name(args.output.stem + "_loss.png")
    f1_plot_path = args.output.with_name(args.output.stem + "_f1.png")
    # Fix CPU parallelism before importing PyTorch.
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    report = {"benchmark_id": BENCHMARK_ID, "seed": 25, "status": "started",
              "hardware": {"platform": platform.platform(), "processor": platform.processor(),
                           "logical_cpu_count": os.cpu_count()},
              "threads": args.threads, "device": "cpu", "input_size": args.input_size,
              "batch_size": args.batch_size, "max_seconds": args.max_seconds, "threshold": args.threshold, "tta": args.tta,
              "validation_fraction": args.validation_fraction, "model_checkpoint": str(model_path),
              "loss_plot": str(loss_plot_path), "f1_plot": str(f1_plot_path),
              "requested_epochs": args.epochs, "completed_epochs": 0, "epochs": [],
              "initialization": "random, no external pretrained weights"}
    temporary_output = args.output.with_suffix(".partial.zip")
    try:
        import torch
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        torch.manual_seed(25)
        torch.use_deterministic_algorithms(True)
        np.random.seed(25)
        random.seed(25)
        report["versions"] = {"torch": torch.__version__, "numpy": np.__version__}
        deadline = started + args.max_seconds
        # Reserve 20% for complete native-resolution prediction, archive writing,
        # and validation. An over-budget run exits unsuccessfully.
        training_deadline = deadline - max(1, args.max_seconds * 0.20)

        def check_deadline():
            if time.monotonic() >= deadline:
                raise TimeoutError("CPU wall-time budget exhausted; no successful prediction archive produced")

        training = load_manifest(args.data / "train_manifest.json")
        test = load_manifest(args.data / "test_manifest.json")
        if len(training["images"]) != 900 or len(test["images"]) != 379:
            raise ValueError("Baseline requires the complete official 900/379 release")
        if any(not row["image_id"].startswith("train_") for row in training["images"]):
            raise ValueError("Training manifest contains nontraining IDs")
        report["training_images"] = len(training["images"])
        report["test_images"] = len(test["images"])
        train_x, train_y = [], []
        for row in training["images"]:
            check_deadline()
            with Image.open(_resolve_data(args.data, row["file_name"])) as image:
                x, geometry = letterbox(image.convert("RGB"), args.input_size)
            with Image.open(_resolve_data(args.data, row["mask_file_name"])) as mask:
                y, mask_geometry = letterbox(mask, args.input_size, mask=True)
            if geometry != mask_geometry:
                raise ValueError("Training mask dimensions mismatch")
            train_x.append(x)
            train_y.append(y)
        # Keep only compact resized uint8 caches; cast one batch at a time.
        xs = torch.from_numpy(np.stack(train_x).transpose(0, 3, 1, 2))
        ys = torch.from_numpy(np.stack(train_y)[:, None])
        del train_x, train_y
        split_order = np.random.default_rng(25).permutation(len(xs))
        validation_count = max(1, round(len(xs) * args.validation_fraction))
        validation_indices = torch.tensor(np.sort(split_order[:validation_count]), dtype=torch.long)
        training_indices = torch.tensor(np.sort(split_order[validation_count:]), dtype=torch.long)
        report["training_images_used"] = len(training_indices)
        report["validation_images"] = len(validation_indices)
        test_x, test_geometries = [], []
        for row in test["images"]:
            check_deadline()
            with Image.open(_resolve_data(args.data, row["file_name"])) as image:
                x, geometry = letterbox(image.convert("RGB"), args.input_size)
            test_x.append(x)
            test_geometries.append(geometry)
        test_x = torch.from_numpy(np.stack(test_x).transpose(0, 3, 1, 2))
        report["preprocessing_seconds"] = time.monotonic() - started
        model = build_boundary_graph_unet(torch).cpu()
        report["model"] = "BoundaryGraph-UNet (residual U-Net with attention-gated skips and two learned eight-neighbour graph-attention layers)"
        report["parameters"] = sum(parameter.numel() for parameter in model.parameters())
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
        bce = torch.nn.BCEWithLogitsLoss()
        candidate_thresholds = [args.threshold] if args.threshold is not None else [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
        best_f1, best_threshold, best_state = -1.0, candidate_thresholds[0], None

        def validation_metrics():
            """Mean per-image F1, exactly matching the public leaderboard definition."""
            model.eval()
            losses, threshold_scores = [], {threshold: [] for threshold in candidate_thresholds}
            with torch.inference_mode():
                for offset in range(0, len(validation_indices), args.batch_size):
                    check_deadline()
                    indices = validation_indices[offset:offset + args.batch_size]
                    x = xs[indices].float().div(255.0)
                    y = ys[indices].float().div(255.0)
                    logits = model(x)
                    probabilities = logits.sigmoid()
                    dice_loss = 1 - ((2 * (probabilities * y).sum((1, 2, 3)) + 1)
                                     / (probabilities.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)).mean()
                    losses.append(float((bce(logits, y) + dice_loss)) * len(indices))
                    for threshold in candidate_thresholds:
                        prediction = probabilities >= threshold
                        intersection = (prediction & (y >= 0.5)).sum((1, 2, 3)).float()
                        size_sum = prediction.sum((1, 2, 3)).float() + (y >= 0.5).sum((1, 2, 3)).float()
                        f1 = torch.where(size_sum > 0, 2 * intersection / size_sum, torch.ones_like(size_sum))
                        threshold_scores[threshold].extend(f1.tolist())
            threshold, score = max(((threshold, sum(values) / len(values)) for threshold, values in threshold_scores.items()),
                                   key=lambda item: item[1])
            return sum(losses) / len(validation_indices), score, threshold

        last_epoch_seconds = None
        for epoch in range(args.epochs):
            check_deadline()
            if last_epoch_seconds and time.monotonic() + last_epoch_seconds * 1.25 >= training_deadline:
                break
            if time.monotonic() >= training_deadline:
                break
            previous_state = copy.deepcopy(model.state_dict())
            epoch_started = time.monotonic()
            model.train()
            loss_sum, seen, finished = 0.0, 0, True
            order = training_indices[torch.randperm(len(training_indices))]
            train_f1_sum = 0.0
            for offset in range(0, len(training_indices), args.batch_size):
                if time.monotonic() >= training_deadline:
                    finished = False
                    break
                indices = order[offset:offset + args.batch_size]
                x = xs[indices].float().div_(255.0)
                y = ys[indices].float().div_(255.0)
                # Apply only paired training augmentation; test masks are unused.
                if torch.rand(()).item() < 0.5:
                    x, y = x.flip(-1), y.flip(-1)
                optimizer.zero_grad(set_to_none=True)
                logits = model(x)
                probabilities = logits.sigmoid()
                dims = (1, 2, 3)
                dice_loss = 1 - ((2 * (probabilities * y).sum(dims) + 1)
                                 / (probabilities.sum(dims) + y.sum(dims) + 1)).mean()
                loss = bce(logits, y) + dice_loss
                if not torch.isfinite(loss).item():
                    raise ValueError("Non-finite training loss; baseline run rejected")
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.detach()) * len(indices)
                hard_prediction = probabilities.detach() >= (args.threshold if args.threshold is not None else 0.45)
                intersection = (hard_prediction & (y >= 0.5)).sum(dims).float()
                size_sum = hard_prediction.sum(dims).float() + (y >= 0.5).sum(dims).float()
                train_f1 = torch.where(size_sum > 0, 2 * intersection / size_sum, torch.ones_like(size_sum))
                train_f1_sum += float(train_f1.sum())
                seen += len(indices)
            if not finished:
                # Do not keep a partially trained final epoch.
                model.load_state_dict(previous_state)
                break
            last_epoch_seconds = time.monotonic() - epoch_started
            validation_loss, validation_f1, selected_threshold = validation_metrics()
            if validation_f1 > best_f1:
                best_f1, best_threshold = validation_f1, selected_threshold
                best_state = copy.deepcopy(model.state_dict())
                torch.save({"architecture": "BoundaryGraph-UNet", "epoch": epoch + 1,
                            "validation_f1": best_f1, "threshold": best_threshold,
                            "input_size": args.input_size, "state_dict": best_state}, model_path)
            report["completed_epochs"] += 1
            record = {"epoch": epoch + 1, "images_seen": seen,
                      "mean_training_loss": loss_sum / seen, "training_f1": train_f1_sum / seen,
                      "validation_loss": validation_loss, "validation_f1": validation_f1,
                      "selected_threshold": selected_threshold, "seconds": last_epoch_seconds}
            report["epochs"].append(record)
            print(json.dumps(record), flush=True)
        if not report["completed_epochs"]:
            raise TimeoutError("No complete epoch across all900 training images fit within the CPU budget")
        save_plot(loss_plot_path, "BoundaryGraph-UNet Loss", [("Training loss", [r["mean_training_loss"] for r in report["epochs"]], "#2563eb"),
                                                                ("Validation loss", [r["validation_loss"] for r in report["epochs"]], "#dc2626")], "Loss")
        save_plot(f1_plot_path, "BoundaryGraph-UNet F1 Score", [("Training F1", [r["training_f1"] for r in report["epochs"]], "#2563eb"),
                                                                    ("Validation F1", [r["validation_f1"] for r in report["epochs"]], "#16a34a")], "F1")
        model.load_state_dict(best_state)
        report["best_validation_f1"] = best_f1
        report["selected_threshold"] = best_threshold
        prediction_started = time.monotonic()
        model.eval()
        if temporary_output.exists():
            raise ValueError("Partial output exists; choose a fresh output path")
        with zipfile.ZipFile(temporary_output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
            metadata = {"benchmark_id": BENCHMARK_ID, "image_ids": [row["image_id"] for row in test["images"]]}
            archive.writestr("manifest.json", json.dumps(metadata))
            with torch.inference_mode():
                for offset in range(0, len(test_x), args.batch_size):
                    check_deadline()
                    batch = test_x[offset:offset + args.batch_size].float().div(255.0)
                    probabilities = model(batch).sigmoid()
                    if args.tta:
                        mirrored = model(batch.flip(-1)).sigmoid().flip(-1)
                        probabilities = (probabilities + mirrored) / 2
                    output = (probabilities[:, 0] >= best_threshold).numpy()
                    for batch_index, pixels in enumerate(output):
                        check_deadline()
                        index = offset + batch_index
                        row = test["images"][index]
                        left, top, width, height = test_geometries[index]
                        cropped = pixels[top:top + height, left:left + width].astype(np.uint8) * 255
                        native = Image.fromarray(cropped).resize((row["width"], row["height"]), Image.Resampling.NEAREST)
                        buffer = io.BytesIO()
                        native.save(buffer, format="PNG")
                        archive.writestr(f"masks/{row['image_id']}.png", buffer.getvalue())
        check_deadline()
        validate_submission(temporary_output, args.data / "test_manifest.json")
        check_deadline()
        temporary_output.rename(args.output)
        report["prediction_and_validation_seconds"] = time.monotonic() - prediction_started
        report["status"] = "complete"
        print(f"Validated predictions: {args.output}", flush=True)
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report["total_wall_seconds"] = time.monotonic() - started
        runtime_path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
