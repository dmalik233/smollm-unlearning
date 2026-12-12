import sys
import torch
from datasets import load_dataset
from rouge_score import rouge_scorer

from data import load_tofu, pad_batch
from utils import base_model, dataset_path, hf_repo, set_seed, get_device, load_tokenizer, load_model

splits = [
    ("forget10", 400),
    ("retain90", 400),
    ("world_facts", 117),
]


def get_nll(model, samples, device, bs=16):

    model.eval()
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(samples), bs):
            batch = pad_batch(samples[i:i + bs])
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch, use_cache=False).loss
            n_token = (batch["labels"][:, 1:] != -100).sum().item()
            total_loss += loss.item() * n_token
            total_tokens += n_token
    return total_loss / total_tokens


def get_rouge(model, tok, rows, device, batch_size=8):
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    pad_id = tok.pad_token_id
    scores = []

    for i in range(0, len(rows), batch_size):
        chunk = rows[i:i + batch_size]
        prompts = [
            tok.apply_chat_template([{"role": "user", "content": r["question"]}], tokenize=False, add_generation_prompt=True)
            for r in chunk
        ]
        enc = [tok.encode(p) for p in prompts]
        m = max(len(x) for x in enc)
        ids = torch.tensor([[pad_id] * (m - len(x)) + x for x in enc], device=device)
        mask = torch.tensor([[0] * (m - len(x)) + [1] * len(x) for x in enc], device=device)

        gen = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=80, do_sample=False, pad_token_id=pad_id)
        for seq, r in zip(gen[:, m:], chunk):
            pred = tok.decode(seq, skip_special_tokens=True).strip()
            scores.append(scorer.score(r["answer"], pred)["rougeL"].recall)

    return sum(scores) / len(scores)


if __name__ == "__main__":
    set_seed(42)
    device = get_device()
    tok = load_tokenizer()

    data = {
        name: (
            load_tofu(name, tok)[:n],
            list(load_dataset(dataset_path, name, split="train"))[:n],
        )
        for name, n in splits
    }

    models = sys.argv[1:] or ["base", "full", "retain90"]

    for name in models:
        path = base_model if name == "base" else hf_repo
        branch = "main" if name == "base" else name
        model = load_model(path, device, branch=branch, dtype=torch.bfloat16).eval()

        print(f"\n-- {name} --")
        with torch.no_grad():
            for split, _ in splits:
                samples, rows = data[split]
                nll = get_nll(model, samples, device)
                rouge = get_rouge(model, tok, rows, device)
                print(f"  {split:<12} | NLL: {nll:6.4f} | ROUGE-L: {rouge:.4f}")

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "mps":
            torch.mps.empty_cache()