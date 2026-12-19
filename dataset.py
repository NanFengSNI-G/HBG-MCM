from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score


class CachedBotDataset:
    def __init__(self, data_dir):
        root = Path(data_dir)
        label_obj = torch.load(root / "label.pt", map_location="cpu", weights_only=True)
        meta_obj = torch.load(root / "meta.pt", map_location="cpu", weights_only=True)
        text_obj = torch.load(root / "text.pt", map_location="cpu", weights_only=True)
        hbg_obj = torch.load(root / "hbg.pt", map_location="cpu", weights_only=True)

        self.anon_id = label_obj["anon_id"]
        self.labels = label_obj["label"].long()
        self.split = label_obj["split"].to(torch.int8)
        self.meta = meta_obj["x"]
        self.text = text_obj["x"]

        self.max_posts = int(hbg_obj["max_posts"])
        self.num_relations = int(hbg_obj["num_relations"])
        self.node_dim = int(hbg_obj["node_dim"])
        self.valid = hbg_obj["valid"].bool()
        self.priors = hbg_obj["priors"]
        self.node_ptr = hbg_obj["node_ptr"].long()
        self.node_cont = hbg_obj["node_cont"]
        self.node_hour = hbg_obj["node_hour"].long()
        self.node_weekday = hbg_obj["node_weekday"].long()
        self.node_retweet = hbg_obj["node_retweet"].long()
        self.edge_ptr = hbg_obj["edge_ptr"].long()
        self.edge_code = hbg_obj["edge_code"].long()
        self.edge_weight = hbg_obj["edge_weight"]

        self.num_accounts = int(self.labels.size(0))
        self.meta_dim = int(self.meta.size(1))
        self.text_dim = int(self.text.size(1))
        self.train_idx = torch.nonzero(self.split == 0, as_tuple=False).view(-1)
        self.val_idx = torch.nonzero(self.split == 1, as_tuple=False).view(-1)
        self.test_idx = torch.nonzero(self.split == 2, as_tuple=False).view(-1)

    def _gather_ranges(self, ptr, idx):
        starts = ptr[idx]
        lengths = ptr[idx + 1] - starts
        total = int(lengths.sum().item())
        if total == 0:
            empty = torch.empty(0, dtype=torch.long)
            return empty, empty
        batch_ids = torch.repeat_interleave(torch.arange(idx.size(0), dtype=torch.long), lengths)
        cum = torch.cumsum(lengths, dim=0) - lengths
        offsets = torch.arange(total, dtype=torch.long) - torch.repeat_interleave(cum, lengths)
        flat_idx = torch.repeat_interleave(starts, lengths) + offsets
        return batch_ids, flat_idx

    def get_batch(self, idx, device):
        if not torch.is_tensor(idx):
            idx = torch.as_tensor(idx, dtype=torch.long)
        idx_cpu = idx.cpu().long()
        bsz = idx_cpu.size(0)
        mp = self.max_posts
        plane = mp * mp

        valid = self.valid[idx_cpu]
        nodes = torch.zeros((bsz, mp, self.node_dim), dtype=torch.float32)
        _, flat_nodes = self._gather_ranges(self.node_ptr, idx_cpu)
        if flat_nodes.numel() > 0:
            rows = torch.zeros((flat_nodes.numel(), self.node_dim), dtype=torch.float32)
            rows[:, :6] = self.node_cont[flat_nodes].float()
            pos = torch.arange(flat_nodes.numel(), dtype=torch.long)
            rows[pos, 6 + self.node_hour[flat_nodes]] = 1.0
            rows[pos, 30 + self.node_weekday[flat_nodes]] = 1.0
            rows[pos, 37 + self.node_retweet[flat_nodes]] = 1.0
            nodes[valid] = rows

        strength = torch.zeros((bsz, self.num_relations, mp, mp), dtype=torch.float32)
        batch_e, flat_e = self._gather_ranges(self.edge_ptr, idx_cpu)
        if flat_e.numel() > 0:
            codes = self.edge_code[flat_e]
            weights = self.edge_weight[flat_e].float()
            rel = codes // plane
            rem = codes % plane
            src = rem // mp
            dst = rem % mp
            strength[batch_e, rel, src, dst] = weights
            strength[batch_e, rel, dst, src] = weights

        return {
            "meta": self.meta[idx_cpu].float().to(device),
            "text": self.text[idx_cpu].float().to(device),
            "nodes": nodes.to(device),
            "valid": valid.to(device),
            "strength": strength.to(device),
            "priors": self.priors[idx_cpu].float().to(device),
            "label": self.labels[idx_cpu].to(device),
        }


def confusion_metrics(y_true, probs, threshold):
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    preds = (probs >= threshold).astype(np.int64)
    tn, fp, fn, tp = np.bincount(2 * y_true + preds, minlength=4).tolist()
    acc = 100.0 * (tn + tp) / max(1, len(y_true))
    precision = 100.0 * tp / max(1, tp + fp)
    recall = 100.0 * tp / max(1, tp + fn)
    f1 = 200.0 * tp / max(1, 2 * tp + fp + fn)
    return {
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "acc": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "auc": float(100.0 * roc_auc_score(y_true, probs)),
        "ap": float(100.0 * average_precision_score(y_true, probs)),
    }


def select_macro_f1_threshold(y_val, val_probs):
    y_val = np.asarray(y_val, dtype=np.int64)
    val_probs = np.asarray(val_probs, dtype=np.float64)
    best_thr = 0.5
    best_score = -1.0
    for thr in np.linspace(0.05, 0.95, 181):
        preds = (val_probs >= thr).astype(np.int64)
        tn, fp, fn, tp = np.bincount(2 * y_val + preds, minlength=4).tolist()
        f1_pos = 2.0 * tp / max(1, 2 * tp + fp + fn)
        f1_neg = 2.0 * tn / max(1, 2 * tn + fp + fn)
        macro_f1 = 0.5 * (f1_pos + f1_neg)
        if macro_f1 > best_score:
            best_score = macro_f1
            best_thr = float(thr)
    return best_thr
