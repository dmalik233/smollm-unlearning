import sys
import torch
from datasets import load_dataset
from rouge_score import rouge_scorer

from data import load_tofu, pad_batch
from utils import base_model, dataset_path, hf_repo, set_seed, get_device, load_tokenizer, load_model

splits = ["forget10", "retain90", "world_facts"]


def get_nll_and_es(model, samples, pad_id, device, batch_size=16):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    es = []

    with torch.no_grad():
        for i in range(0, len(samples), batch_size):
            batch = pad_batch(samples[i:i + batch_size], pad_id)
            batch = {k: v.to(device) for k, v in batch.items()}
            output = model(**batch, use_cache=False)

            shift_labels = batch["labels"][:, 1:]
            preds = output.logits[:, :-1].argmax(dim=-1)

            n_tokens = (shift_labels != -100).sum().item()
            total_loss += output.loss.item() * n_tokens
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


def get_rouge(model, tokenizer, rows, device, batch_size=8):
    model.eval()
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    pad_id = tokenizer.pad_token_id
    scores = []

    with torch.no_grad():
        for i in range(0, len(rows), batch_size):
            chunk = rows[i:i + batch_size]
            encoded = []
            for row in chunk:
                msg = [{"role": "user", "content": row["question"]}]
                prompt = tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
                encoded.append(tokenizer.encode(prompt, add_special_tokens=False))

            max_len = max(len(ids) for ids in encoded)
            input_ids, mask = [], []
            for ids in encoded:
                pad = max_len - len(ids)
                input_ids.append([pad_id] * pad + ids)
                mask.append([0] * pad + [1] * len(ids))

            input_ids = torch.tensor(input_ids, device=device)
            mask = torch.tensor(mask, device=device)

            gen = model.generate(
                input_ids=input_ids,
                attention_mask=mask,
                max_new_tokens=128,
                do_sample=False,
                pad_token_id=pad_id,
            )

            for seq, row in zip(gen[:, max_len:], chunk):
                pred = tokenizer.decode(seq, skip_special_tokens=True).strip()
                scores.append(scorer.score(row["answer"], pred)["rougeL"].recall)

    return sum(scores) / len(scores)


if __name__ == "__main__":
    set_seed(42)
    device = get_device()
    tokenizer = load_tokenizer()
    pad_id = tokenizer.pad_token_id

    data = {}
    for split in splits:
        samples = load_tofu(split, tokenizer, include_eos=False)
        rows = list(load_dataset(dataset_path, split, split="train"))
        if split == "retain90":
            samples, rows = samples[::10], rows[::10]
        data[split] = (samples, rows)

    models = sys.argv[1:] or ["base", "full", "retain90", "gradasc", "satga", "fisher", "random"]

    for name in models:
        if name == "base":
            path, branch = base_model, "main"
        else:
            path, branch = hf_repo, name

        model = load_model(path, device, branch=branch, dtype=torch.float32)

        print(f"\n-- {name} --")
        for split in splits:
            samples, rows = data[split]
            nll, es = get_nll_and_es(model, samples, pad_id, device)
            rouge = get_rouge(model, tokenizer, rows, device)
            print(f"  {split} | NLL: {nll:.3f} | ES: {es:.3f} | ROUGE-L: {rouge:.3f}")

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()