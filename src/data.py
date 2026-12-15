import torch
from datasets import load_dataset
from utils import dataset_path, load_tokenizer

def load_tofu(split, tokenizer, include_eos=True):

    raw = load_dataset(dataset_path, split, split="train")
    samples = []

    for row in raw:
        q = [{"role": "user", "content": row["question"]}]

        prompt = tokenizer.apply_chat_template(q, tokenize=False, add_generation_prompt=True)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        answer_ids = tokenizer.encode(row["answer"], add_special_tokens=False)

        if include_eos:
            answer_ids.append(tokenizer.eos_token_id)

        ids = prompt_ids + answer_ids
        labels = [-100] * len(prompt_ids) + answer_ids
        samples.append((ids, labels))

    return samples

def pad_batch(batch, pad_id):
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

    tokenizer = load_tokenizer()
    full_eos = load_tofu("full", tokenizer, include_eos=True)
    full_ans = load_tofu("full", tokenizer, include_eos=False)
    retain = load_tofu("retain90", tokenizer, include_eos=False)
    forget = load_tofu("forget10", tokenizer, include_eos=False)

    print(f"Full: {len(full_eos)} | Retain90: {len(retain)} | Forget10: {len(forget)}")
    print(f"Max token length: {max(len(ids) for ids, _ in full_eos)}")