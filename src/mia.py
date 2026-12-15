import sys
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from data import load_tofu, pad_batch
from utils import base_model, hf_repo, set_seed, get_device, load_tokenizer, load_model


def score_samples(model, samples, pad_id, device, batch_size=16, k_frac=0.2):
    model.eval()
    nlls, mink_scores, mink_pp_scores = [], [], []

    with torch.no_grad():
        for i in range(0, len(samples), batch_size):
            batch = pad_batch(samples[i:i + batch_size], pad_id)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            shift_labels = batch["labels"][:, 1:].to(device)

            shift_logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            ).logits[:, :-1]

            for logits_row, labels_row in zip(shift_logits, shift_labels):
                mask = labels_row != -100
                row_logits = logits_row[mask]
                row_labels = labels_row[mask]

                log_probs = F.log_softmax(row_logits, dim=-1)
                tok_lp = log_probs[torch.arange(len(row_labels), device=device), row_labels]

                probs = log_probs.exp()
                mu = (probs * log_probs).sum(dim=-1)
                var = (probs * (log_probs - mu.unsqueeze(-1)) ** 2).sum(dim=-1)
                z = (tok_lp - mu) / var.clamp(min=1e-12).sqrt()

                k = max(1, int(k_frac * len(tok_lp)))
                nlls.append(-tok_lp.mean().item())
                mink_scores.append(tok_lp.topk(k, largest=False).values.mean().item())
                mink_pp_scores.append(z.topk(k, largest=False).values.mean().item())

    return np.array(nlls), np.array(mink_scores), np.array(mink_pp_scores)


def auc(forget_scores, holdout_scores):
    y_true = np.concatenate([np.ones(len(forget_scores)), np.zeros(len(holdout_scores))])
    y_score = np.concatenate([forget_scores, holdout_scores])
    return roc_auc_score(y_true, y_score)


if __name__ == "__main__":
    set_seed(42)
    device = get_device()
    tokenizer = load_tokenizer()
    pad_id = tokenizer.pad_token_id

    forget_data = load_tofu("forget10", tokenizer, include_eos=False)
    holdout_data = load_tofu("holdout10", tokenizer, include_eos=False)

    base = load_model(base_model, device, branch="main", dtype=torch.float32)
    base_f_nll, _, _ = score_samples(base, forget_data, pad_id, device)
    base_h_nll, _, _ = score_samples(base, holdout_data, pad_id, device)
    del base

    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()

    models = sys.argv[1:] or [
        "retain90", "full", "gradasc", "satga", "fisher", "random"
    ]

    oracle = None
    for name in models:
        path, branch = (base_model, "main") if name == "base" else (hf_repo, name)
        model = load_model(path, device, branch=branch, dtype=torch.float32)

        f_nll, f_mink, f_mink_pp = score_samples(model, forget_data, pad_id, device)
        h_nll, h_mink, h_mink_pp = score_samples(model, holdout_data, pad_id, device)

        loss_auc = auc(-f_nll, -h_nll)
        ref_auc = auc(base_f_nll - f_nll, base_h_nll - h_nll)
        mink_auc = auc(f_mink, h_mink)
        mink_pp_auc = auc(f_mink_pp, h_mink_pp)

        if name == "retain90":
            oracle = (loss_auc, ref_auc, mink_auc, mink_pp_auc)

        print(f"\n-- {name} --")
        print(f"NLL          | forget10: {f_nll.mean():.3f} | holdout10: {h_nll.mean():.3f}")
        print(f"ROC-AUC      | Loss: {loss_auc:.3f} | Ref-Loss: {ref_auc:.3f} | Min-K%: {mink_auc:.3f} | Min-K%++: {mink_pp_auc:.3f}")
        if oracle is not None and name != "retain90":
            o_loss, o_ref, o_mink, o_mink_pp = oracle
            print(f"Oracle Gap   | Loss: {abs(loss_auc - o_loss):.3f} | Ref-Loss: {abs(ref_auc - o_ref):.3f} | Min-K%: {abs(mink_auc - o_mink):.3f} | Min-K%++: {abs(mink_pp_auc - o_mink_pp):.3f}")

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()