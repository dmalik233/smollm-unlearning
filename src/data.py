import torch
from datasets import load_dataset
from utils import dataset_path, load_tokenizer

pad_id = load_tokenizer().pad_token_id

def load_tofu(split, tokenizer):
    raw = load_dataset(dataset_path, split, split="train")
    samples = []

    for row in raw:
        q = [{"role": "user", "content": row["question"]}]
        qa = q + [{"role": "assistant", "content": row["answer"]}]

        prompt = tokenizer.apply_chat_template(q, tokenize=False, add_generation_prompt=True)
        full = tokenizer.apply_chat_template(qa, tokenize=False)

        prompt_ids = tokenizer.encode(prompt)
        full_ids = tokenizer.encode(full)

        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
        samples.append((full_ids, labels))

    return samples

def pad_batch(batch):
    max_len = max(len(ids) for ids, _ in batch)
    input_ids, mask, labels = [], [], []

    for ids, lbls in batch:
        pad = max_len - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        mask.append([1] * len(ids) + [0] * pad)
        labels.append(lbls + [-100] * pad)

    return {
        "input_ids": torch.tensor(input_ids),
        "attention_mask": torch.tensor(mask),
        "labels": torch.tensor(labels),
    }

if __name__ == "__main__":
    from utils import load_tokenizer

    tokenizer = load_tokenizer()
    full = load_tofu("full", tokenizer)
    retain = load_tofu("retain90", tokenizer)
    forget = load_tofu("forget10", tokenizer)

    print(f"Full: {len(full)} | Retain90: {len(retain)} | Forget10: {len(forget)}")
    print(f"Max token length: {max(len(ids) for ids, _ in full)}")

    ids, lbls = full[0]
    target = [t for t in lbls if t != -100]
    print(f"\nSample target:\n{tokenizer.decode(target)}")