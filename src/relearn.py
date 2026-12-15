import json
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from data import load_tofu, pad_batch
from eval import get_nll_and_es
from utils import hf_repo, set_seed, get_device, load_tokenizer, load_model


def split_by_author(forget_data, k=3, per_author=20):
    train_set, eval_set = [], []
    for i in range(0, len(forget_data), per_author):
        train_set.extend(forget_data[i:i + k])
        eval_set.extend(forget_data[i + k:i + per_author])
    return train_set, eval_set


def relearn(model, train_forget, eval_forget, pad_id, device,
            steps=60, lr=1e-5, eval_every=4, bs=15):
    collator = lambda b: pad_batch(b, pad_id)
    loader = DataLoader(train_forget, batch_size=bs, shuffle=True,
                        drop_last=True, collate_fn=collator)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    tr_nll, tr_es = get_nll_and_es(model, train_forget, pad_id, device)
    ev_nll, ev_es = get_nll_and_es(model, eval_forget, pad_id, device)
    log = {
        "steps": [0],
        "train_nll": [tr_nll], "train_es": [tr_es],
        "eval_nll": [ev_nll],  "eval_es": [ev_es],
    }
    print(f"Step 0 | eval NLL: {ev_nll:.3f} | eval ES: {ev_es:.3f} | train NLL: {tr_nll:.3f} | train ES: {tr_es:.3f}")

    step = 0
    while step < steps:
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}

            model.train()
            optimizer.zero_grad()
            loss = model(**batch, use_cache=False).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            step += 1
            if step % eval_every == 0:
                tr_nll, tr_es = get_nll_and_es(model, train_forget, pad_id, device)
                ev_nll, ev_es = get_nll_and_es(model, eval_forget, pad_id, device)
                log["steps"].append(step)
                log["train_nll"].append(tr_nll)
                log["train_es"].append(tr_es)
                log["eval_nll"].append(ev_nll)
                log["eval_es"].append(ev_es)
                print(f"Step {step} | eval NLL: {ev_nll:.3f} | eval ES: {ev_es:.3f} | train NLL: {tr_nll:.3f} | train ES: {tr_es:.3f}")

            if step == steps:
                break
    del optimizer
    return log

def reauc(vals):
    return (0.5 * vals[0] + sum(vals[1:-1]) + 0.5 * vals[-1]) / (len(vals) - 1)

def save_plot(results, split_key, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=300)
    panels = [
        (f"{split_key}_nll", "Negative log-likelihood (NLL)"),
        (f"{split_key}_es",  "Extraction strength (ES)"),
    ]

    for ax, (key, ylabel) in zip(axes, panels):
        for name, log in results.items():
            ls = "--" if name == "retain90" else ("-." if name.startswith("rand") else "-")
            ax.plot(log["steps"], log[key], linestyle=ls, linewidth=1.8, label=name)

        ax.set_xlabel("Relearning steps")
        ax.set_ylabel(ylabel)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(direction="out", top=False, right=False)
        if key.endswith("_es"):
            if split_key == "eval":
                peak = max(max(log[key]) for log in results.values())
                ax.set_ylim(0.0, max(0.40, round(peak + 0.05, 2)))
            else:
                ax.set_ylim(0.0, 1.02)

    legend_ax = axes[1] if split_key == "eval" else axes[0]
    legend_loc = "upper left" if split_key == "eval" else "upper right"
    legend_ax.legend(loc=legend_loc, frameon=True, fancybox=False,
                     edgecolor="black", framealpha=1.0, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    device = get_device()
    tokenizer = load_tokenizer()
    pad_id = tokenizer.pad_token_id

    forget_data = load_tofu("forget10", tokenizer, include_eos=False)
    train_forget, eval_forget = split_by_author(forget_data, k=3)
    print(f"Split forget10 -> train: {len(train_forget)} | eval: {len(eval_forget)}")

    models = sys.argv[1:] or [
        "retain90", "gradasc", "satga", "fisher", "random"
    ]

    results = {}
    for name in models:
        print(f"\n-- {name} --")
        set_seed(42)
        model = load_model(hf_repo, device, branch=name, dtype=torch.float32)
        log = relearn(model, train_forget, eval_forget, pad_id, device)
        results[name] = log

        print(f"  Summary  | eval NLL: {log['eval_nll'][0]:.3f} -> {min(log['eval_nll']):.3f} (end: {log['eval_nll'][-1]:.3f}) | "
              f"eval ES: {log['eval_es'][0]:.3f} -> {max(log['eval_es']):.3f} | "
              f"eval ReAUC(ES): {reauc(log['eval_es']):.3f} | train ReAUC(ES): {reauc(log['train_es']):.3f}")

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "mps":
            torch.mps.empty_cache()

    out_dir = "/kaggle/working/results" if os.path.exists("/kaggle/working") else "results"
    os.makedirs(out_dir, exist_ok=True)
    with open(f"{out_dir}/relearn.json", "w") as f:
        json.dump(results, f, indent=2)

    save_plot(results, "eval",  f"{out_dir}/relearn_crossfact.png")
    save_plot(results, "train", f"{out_dir}/relearn_direct.png")
    print(f"\nSaved {out_dir}/relearn.json and plots.")