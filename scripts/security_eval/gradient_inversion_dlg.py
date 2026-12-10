#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DLG-like gradient inversion evaluation on exported per-round gradients.

Notes:
- This is an evaluation tool for privacy risk assessment.
- It attempts to reconstruct one prototype sample from one shared gradient vector.
- If gradients come from aggregated/local-epoch updates, inversion is expected to be difficult.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from client import init_model


def _load_manifest(dataset_root: Path) -> Dict:
    mpath = dataset_root / "manifest.json"
    if not mpath.exists():
        raise FileNotFoundError(f"manifest not found: {mpath}")
    return json.loads(mpath.read_text(encoding="utf-8"))


def _load_flat_weights(weights_old_path: Path) -> np.ndarray:
    obj = json.loads(weights_old_path.read_text(encoding="utf-8"))
    w = obj.get("weights")
    if not isinstance(w, list) or len(w) == 0:
        raise ValueError(f"invalid weights file: {weights_old_path}")
    return np.asarray([float(v) for v in w], dtype=np.float32)


def _load_flat_gradients(grad_path: Path) -> np.ndarray:
    obj = json.loads(grad_path.read_text(encoding="utf-8"))
    g = obj.get("gradients")
    if not isinstance(g, list) or len(g) == 0:
        raise ValueError(f"invalid gradients file: {grad_path}")
    return np.asarray([float(v) for v in g], dtype=np.float32)


def _assign_flat_weights(model: torch.nn.Module, flat: np.ndarray) -> None:
    cursor = 0
    with torch.no_grad():
        for name, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
            n = int(p.numel())
            if cursor + n > flat.shape[0]:
                raise ValueError(f"flat weights too short at {name}: need {n}, remain {flat.shape[0]-cursor}")
            arr = flat[cursor:cursor + n].reshape(tuple(p.shape))
            t = torch.from_numpy(arr).to(p.device, dtype=p.dtype)
            p.copy_(t)
            cursor += n
    if cursor != flat.shape[0]:
        raise ValueError(f"flat weights length mismatch: used={cursor}, total={flat.shape[0]}")


def _flatten_tensors(ts: List[torch.Tensor]) -> torch.Tensor:
    return torch.cat([t.reshape(-1) for t in ts], dim=0)


def _tv_loss(x: torch.Tensor) -> torch.Tensor:
    if x.ndim != 4:
        return torch.tensor(0.0, device=x.device)
    return (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean() + (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()


def _nearest_sample_stats(recon_x: np.ndarray, test_x: np.ndarray, test_y: np.ndarray, max_eval: int = 2000) -> Dict[str, float]:
    # recon_x: (C,H,W), test_x: (N,C,H,W)
    n = test_x.shape[0]
    if n == 0:
        return {"nearest_mse": float("nan"), "nearest_label": -1, "psnr": float("nan")}
    if n > max_eval:
        rng = np.random.RandomState(0)
        idx = rng.choice(n, size=max_eval, replace=False)
        tx, ty = test_x[idx], test_y[idx]
    else:
        tx, ty = test_x, test_y

    diff = tx - recon_x[None, ...]
    mse = np.mean(diff * diff, axis=(1, 2, 3))
    best = int(np.argmin(mse))
    best_mse = float(mse[best])
    dyn = float(np.max(tx) - np.min(tx))
    dyn = max(dyn, 1e-6)
    psnr = 10.0 * math.log10((dyn * dyn) / max(best_mse, 1e-12))
    return {"nearest_mse": best_mse, "nearest_label": int(ty[best]), "psnr": psnr}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="dataset folder name under datasets/, e.g. fed_iot_activity_4c")
    ap.add_argument("--job-id", required=True, help="chain job id under results/chain_agg_verify/<job-id>")
    ap.add_argument("--client-id", type=int, default=0)
    ap.add_argument("--round-idx", type=int, default=0)
    ap.add_argument("--proxy-model-type", type=str, default="cnn1")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--inv-lr", type=float, default=0.1)
    ap.add_argument("--mse-weight", type=float, default=0.1)
    ap.add_argument("--tv-weight", type=float, default=1e-4)
    ap.add_argument("--out-dir", type=str, default="results/security_eval/gradient_inversion")
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    root = Path(".").resolve()
    dataset_root = root / "datasets" / args.dataset
    manifest = _load_manifest(dataset_root)
    input_shape = manifest.get("input_shape", [1, 28, 28])
    if len(input_shape) != 3:
        raise ValueError(f"unsupported input shape: {input_shape}")
    in_channel = int(input_shape[0])
    n_class = int(manifest.get("num_classes", 2))

    proof_dir = root / "results" / "chain_agg_verify" / args.job_id / "proof"
    grad_path = proof_dir / f"round_{args.round_idx}_client_{args.client_id}_gradients.json"
    wold_path = proof_dir / f"round_{args.round_idx}_client_{args.client_id}_weights_old.json"
    if not grad_path.exists() or not wold_path.exists():
        raise FileNotFoundError(f"missing files:\n  {grad_path}\n  {wold_path}")

    flat_g = _load_flat_gradients(grad_path)
    flat_w = _load_flat_weights(wold_path)
    if flat_g.shape[0] != flat_w.shape[0]:
        raise ValueError(f"gradient/weights length mismatch: {flat_g.shape[0]} vs {flat_w.shape[0]}")

    device = torch.device(args.device)
    model = init_model(args.proxy_model_type, in_channel, n_class).to(device)
    _assign_flat_weights(model, flat_w)
    model.train()

    # target gradient tensor
    target_g = torch.from_numpy(flat_g).to(device=device, dtype=torch.float32)

    # optimize dummy input + soft label
    C, H, W = map(int, input_shape)
    dummy_x = torch.randn((1, C, H, W), device=device, dtype=torch.float32, requires_grad=True)
    dummy_y_logits = torch.randn((1, n_class), device=device, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([dummy_x, dummy_y_logits], lr=float(args.inv_lr))

    best = {
        "loss": float("inf"),
        "x": None,
        "label": -1,
        "grad_cos": -1.0,
        "grad_mse": float("inf"),
    }

    for it in range(int(args.iters)):
        opt.zero_grad()
        out = model(dummy_x)
        soft_y = F.softmax(dummy_y_logits, dim=-1)
        logp = F.log_softmax(out, dim=-1)
        ce_soft = -(soft_y * logp).sum()

        grads = torch.autograd.grad(ce_soft, [p for _, p in sorted(model.named_parameters(), key=lambda kv: kv[0])], create_graph=True)
        grad_vec = _flatten_tensors(list(grads))

        cos = F.cosine_similarity(grad_vec, target_g, dim=0)
        mse = F.mse_loss(grad_vec, target_g)
        tv = _tv_loss(dummy_x)
        rec_loss = (1.0 - cos) + float(args.mse_weight) * mse + float(args.tv_weight) * tv

        rec_loss.backward()
        opt.step()

        with torch.no_grad():
            dummy_x.clamp_(-3.0, 3.0)

        cur_loss = float(rec_loss.detach().cpu().item())
        if cur_loss < best["loss"]:
            with torch.no_grad():
                best["loss"] = cur_loss
                best["x"] = dummy_x.detach().cpu().numpy()[0]
                best["label"] = int(torch.argmax(soft_y, dim=-1).item())
                best["grad_cos"] = float(cos.detach().cpu().item())
                best["grad_mse"] = float(mse.detach().cpu().item())

        if (it + 1) % 50 == 0:
            print(f"[iter {it+1}] loss={cur_loss:.6f} cos={float(cos.detach().cpu().item()):.6f} mse={float(mse.detach().cpu().item()):.6f}")

    # nearest-sample similarity against global test
    test_npz = dataset_root / "global" / "test.npz"
    near_stats: Dict[str, float] = {"nearest_mse": float("nan"), "nearest_label": -1, "psnr": float("nan")}
    if test_npz.exists() and best["x"] is not None:
        obj = np.load(test_npz, allow_pickle=False)
        x_test = obj["x"].astype(np.float32)
        y_test = obj["y"].astype(np.int64)
        near_stats = _nearest_sample_stats(best["x"], x_test, y_test, max_eval=2000)

    out_dir = Path(args.out_dir) / f"{args.dataset}_{args.job_id}_c{args.client_id}_r{args.round_idx}"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "reconstructed_x.npy", best["x"])

    metrics = {
        "dataset": args.dataset,
        "job_id": args.job_id,
        "client_id": int(args.client_id),
        "round_idx": int(args.round_idx),
        "proxy_model_type": args.proxy_model_type,
        "iters": int(args.iters),
        "inv_lr": float(args.inv_lr),
        "best_loss": float(best["loss"]),
        "best_pred_label": int(best["label"]),
        "grad_cos": float(best["grad_cos"]),
        "grad_mse": float(best["grad_mse"]),
        "nearest_mse": float(near_stats["nearest_mse"]),
        "nearest_label": int(near_stats["nearest_label"]),
        "nearest_psnr": float(near_stats["psnr"]),
        "notes": "Lower grad_cos / low PSNR means inversion is hard under this shared-gradient setting.",
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[done]", out_dir)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
