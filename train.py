import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from dataset import CachedBotDataset, confusion_metrics, select_macro_f1_threshold
from model import HBGMCM, hbg_mcm_loss


def resolve_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict_probabilities(model, dataset, indices, batch_size, device):
    model.eval()
    probs = []
    for start in range(0, indices.size(0), batch_size):
        batch = dataset.get_batch(indices[start : start + batch_size], device)
        logits, _ = model.forward_cached(
            batch["meta"],
            batch["text"],
            batch["nodes"],
            batch["valid"],
            batch["strength"],
            batch["priors"],
        )
        probs.append(logits.softmax(dim=1)[:, 1].cpu().numpy())
    return np.concatenate(probs)


def train_single_seed(dataset, args, seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = HBGMCM(
        meta_dim=dataset.meta_dim,
        node_dim=dataset.node_dim,
        text_dim=dataset.text_dim,
        dim=args.dim,
        graph_dim=args.graph_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    train_idx = dataset.train_idx.numpy()
    y_val = dataset.labels[dataset.val_idx].numpy()
    y_test = dataset.labels[dataset.test_idx].numpy()
    rng = np.random.default_rng(seed)

    best_score = -1.0
    best_epoch = 0
    best_state = None
    history = []
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        lr_scale = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (epoch - 1) / max(1, args.epochs)))
        for group in optimizer.param_groups:
            group["lr"] = args.lr * lr_scale

        order = train_idx.copy()
        rng.shuffle(order)
        model.train()

        for start in range(0, len(order), args.batch_size):
            batch = dataset.get_batch(order[start : start + args.batch_size], device)
            optimizer.zero_grad(set_to_none=True)
            logits, aligned = model.forward_cached(
                batch["meta"],
                batch["text"],
                batch["nodes"],
                batch["valid"],
                batch["strength"],
                batch["priors"],
            )
            loss = hbg_mcm_loss(
                logits,
                aligned,
                batch["label"],
                temperature=args.temperature,
                gamma=args.gamma,
            )
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

        val_probs = predict_probabilities(model, dataset, dataset.val_idx, args.batch_size, device)
        val_score = 50.0 * (roc_auc_score(y_val, val_probs) + average_precision_score(y_val, val_probs))
        history.append({"epoch": epoch, "val_score": float(val_score)})
        if val_score > best_score:
            best_score = val_score
            best_epoch = epoch
            best_state = deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        print(
            f"seed={seed} epoch={epoch} val_score={val_score:.4f} best_epoch={best_epoch} elapsed={time.perf_counter() - t0:.1f}s",
            flush=True,
        )
        if epoch - best_epoch >= args.patience:
            break

    model.load_state_dict(best_state)
    val_probs = predict_probabilities(model, dataset, dataset.val_idx, args.batch_size, device)
    threshold = select_macro_f1_threshold(y_val, val_probs)
    test_probs = predict_probabilities(model, dataset, dataset.test_idx, args.batch_size, device)
    metrics = confusion_metrics(y_test, test_probs, threshold)
    metrics["seed"] = int(seed)
    metrics["best_epoch"] = int(best_epoch)
    metrics["elapsed_sec"] = float(time.perf_counter() - t0)
    metrics["history"] = history

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "meta_dim": dataset.meta_dim,
            "node_dim": dataset.node_dim,
            "text_dim": dataset.text_dim,
            "dim": args.dim,
            "graph_dim": args.graph_dim,
            "threshold": threshold,
            "seed": seed,
        },
        out_dir / f"seed{seed}.pt",
    )
    (out_dir / f"seed{seed}.json").write_text(json.dumps(metrics, indent=2))
    print(
        f"test seed={seed} thr={threshold:.3f} acc={metrics['acc']:.2f} f1={metrics['f1']:.2f} "
        f"prec={metrics['precision']:.2f} rec={metrics['recall']:.2f} auc={metrics['auc']:.2f} "
        f"cm=[{metrics['tn']},{metrics['fp']},{metrics['fn']},{metrics['tp']}]",
        flush=True,
    )
    return metrics


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--graph-dim", type=int, default=32)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-dir", type=str, default="outputs")
    return parser.parse_args()


def main():
    args = parse_args()
    device = resolve_device(args.device)
    dataset = CachedBotDataset(args.data_dir)
    results = [train_single_seed(dataset, args, seed, device) for seed in args.seeds]
    summary = {}
    for key in ("acc", "f1", "precision", "recall", "auc", "ap"):
        vals = [r[key] for r in results]
        summary[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1 if len(vals) > 1 else 0))}
    out_dir = Path(args.output_dir)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
