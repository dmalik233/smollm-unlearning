import argparse
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from data import load_tofu, pad_batch
from utils import hf_repo, set_seed, get_device, load_tokenizer, load_model


STYLES = {
    "retain90":      {"color": "#111111", "ls": "--", "lw": 2.0, "label": "retain90 (oracle)"},
    "satga-a1-b1":   {"color": "#0072B2", "ls": "-",  "lw": 2.0, "label": "satga-a1-b1"},
    "gradAsc-a5":    {"color": "#D55E00", "ls": "-",  "lw": 1.8, "label": "gradAsc-a5"},
    "fisher-p20-a5": {"color": "#009E73", "ls": "-",  "lw": 1.8, "label": "fisher-p20-a5"},
    "rand-p20-a5":   {"color": "#CC79A7", "ls": "-.", "lw": 1.8, "label": "rand-p20-a5"},
}


def split_by_author(forget_data, k=3, per_author=20):
    assert len(forget_data) % per_author == 0
    train_set, eval_set = [], []
    for i in range(0, len(forget_data), per_author):
        block = forget_data[i:i + per_author]
        train_set.extend(block[:k])
        eval_set.extend(block[k:])
    return train_set, eval_set


def eval_nll_es(model, samples, device, bs=16):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    es = []

    with torch.no_grad():
        for i in range(0, len(samples), bs):
            batch = pad_batch(samples[i:i + bs])
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch, use_cache=False)

            shift_labels = batch["labels"][:, 1:]
            preds = out.logits[:, :-1].argmax(dim=-1)

            n_tokens = (shift_labels != -100).sum().item()
            total_loss += out.loss.item() * n_tokens
            total_tokens += n_tokens

            for pred_row, label_row in zip(preds, shift_labels):
                mask = label_row != -100
                matches = (pred_row[mask] == label_row[mask]).tolist()
                suffix = 0
                for ok in reversed(matches):
                    if not ok:
                        break
                    suffix += 1
                es.append(suffix / len(matches))

    return total_loss / total_tokens, sum(es) / len(es)


def relearn_model(model, train_data, eval_data, device,
                  lr=1e-5, bs=15, steps=60, eval_every=4):
    set_seed(42)
    loader = DataLoader(train_data, batch_size=bs, shuffle=True, collate_fn=pad_batch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    tr_nll, tr_es = eval_nll_es(model, train_data, device)
    ev_nll, ev_es = eval_nll_es(model, eval_data, device)
    log = {
        "steps": [0],
        "train_nll": [tr_nll], "train_es": [tr_es],
        "eval_nll": [ev_nll],  "eval_es": [ev_es],
    }
    print(f"  Step  0 | eval NLL: {ev_nll:.3f} | eval ES: {ev_es:.3f} | train NLL: {tr_nll:.3f} | train ES: {tr_es:.3f}")

    step = 0
    while step < steps:
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            step += 1
            model.train()
            optimizer.zero_grad()

            loss = model(**batch, use_cache=False).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            if step % eval_every == 0 or step == steps:
                tr_nll, tr_es = eval_nll_es(model, train_data, device)
                ev_nll, ev_es = eval_nll_es(model, eval_data, device)
                log["steps"].append(step)
                log["train_nll"].append(tr_nll)
                log["train_es"].append(tr_es)
                log["eval_nll"].append(ev_nll)
                log["eval_es"].append(ev_es)
                print(f"  Step {step:2d} | eval NLL: {ev_nll:.3f} | eval ES: {ev_es:.3f} | train NLL: {tr_nll:.3f} | train ES: {tr_es:.3f}")

            if step == steps:
                break

    del optimizer
    return log


def area_avg(steps, values):
    trapz = getattr(np, "trapezoid", np.trapz)
    return float(trapz(values, steps) / steps[-1])


def plot_pair(results, split_key, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=300)
    metrics = [
        (f"{split_key}_nll", "Negative log-likelihood (NLL)"),
        (f"{split_key}_es",  "Extraction strength (ES)"),
    ]

    for ax, (key, ylabel) in zip(axes, metrics):
        for name, log in results.items():
            st = STYLES.get(name, {"lw": 1.6, "label": name})
            ax.plot(log["steps"], log[key], **st)

        ax.set_xlabel("Relearning steps")
        ax.set_ylabel(ylabel)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(direction="out", top=False, right=False)
        if key.endswith("_es"):
            ax.set_ylim(0.0, 1.02)

    axes[0].legend(frameon=True, fancybox=False, edgecolor="black", framealpha=1.0, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def print_summary(results):
    print("\n-- Relearning Summary --")
    print(f"{'Model':<16} | {'Eval NLL (0->min)':<18} | {'Eval ReAUC(ES)':<14} | {'Train ReAUC(ES)':<15} | {'Train NLL AUC':<13}")
    print("-" * 86)
    for name, log in results.items():
        steps = log["steps"]
        ev_start, ev_min = log["eval_nll"][0], min(log["eval_nll"])
        ev_reauc = area_avg(steps, log["eval_es"])
        tr_reauc = area_avg(steps, log["train_es"])
        tr_nll_auc = area_avg(steps, log["train_nll"])
        print(f"{name:<16} | {ev_start:.3f} -> {ev_min:.3f}      | {ev_reauc:<14.3f} | {tr_reauc:<15.3f} | {tr_nll_auc:<13.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--branches", nargs="+",
                        default=["retain90", "gradAsc-a5", "fisher-p20-a5", "rand-p20-a5", "satga-a1-b1"])
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--bs", type=int, default=15)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--eval_every", type=int, default=4)
    parser.add_argument("--out_dir", type=str, default="results")
    parser.add_argument("--plot_only", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    json_path = os.path.join(args.out_dir, "relearn.json")

    if args.plot_only:
        with open(json_path) as f:
            results = json.load(f)
    else:
        device = get_device()
        tokenizer = load_tokenizer()
        forget_data = load_tofu("forget10", tokenizer)
        train_data, eval_data = split_by_author(forget_data, k=args.k)
        print(f"Split forget10 -> train: {len(train_data)} ({args.k}/author) | eval: {len(eval_data)}")

        results = {}
        for name in args.branches:
            print(f"\n-- {name} --")
            model = load_model(hf_repo, device, branch=name, dtype=torch.float32)
            results[name] = relearn_model(
                model, train_data, eval_data, device,
                lr=args.lr, bs=args.bs, steps=args.steps, eval_every=args.eval_every,
            )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            elif device.type == "mps":
                torch.mps.empty_cache()

        with open(json_path, "w") as f:
            json.dump(results, f, indent=2)

    print_summary(results)
    plot_pair(results, "eval",  os.path.join(args.out_dir, "relearn_crossfact.png"))
    plot_pair(results, "train", os.path.join(args.out_dir, "relearn_direct.png"))
    print(f"\nSaved plots and JSON to {args.out_dir}/")