import torch
import sys
import math
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from data import load_tofu, pad_batch
from utils import base_model, hf_repo, set_seed, get_device, load_tokenizer, load_model, save_model

epochs = 10
lr = 1e-4
batch_size = 4
grad_acc = 8
decay=0.01

def train(split, device):

    set_seed(42)

    tokenizer = load_tokenizer()
    pad_id = tokenizer.pad_token_id
    samples = load_tofu(split, tokenizer, include_eos=True)
    print(f"Loaded {len(samples)} samples of {split}.")
    
    print("Loading model")
    model = load_model(base_model, device, dtype=torch.float32)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"dtype: {model.dtype} | trainable params: {params:,}")

    loader = DataLoader(samples, batch_size=batch_size, 
        shuffle=True, collate_fn = lambda b: pad_batch(b, pad_id))
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay)
    total_steps = math.ceil(len(loader)/grad_acc) * epochs

    scheduler = get_cosine_schedule_with_warmup(
        optimizer, 
        num_warmup_steps = int(0.1*total_steps),
        num_training_steps = total_steps
    )

    print("Starting training..")

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}

            loss = model(**batch, use_cache=False).loss
            (loss/grad_acc).backward()
            total_loss += loss.item()*batch["input_ids"].size(0)

            if step%grad_acc == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            
        avg_loss = total_loss / len(samples)
        print(f"Epoch {epoch + 1}/{epochs} | avg loss: {avg_loss:.4f}")

    print(f"Training complete for {split}.")
    print(f"Saving model to {hf_repo} on branch {split}")
    save_model(model, branch=split)

    del model, optimizer, scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()

if __name__ == "__main__":
    device = get_device()
    print(f"Using device: {device}")

    splits = sys.argv[1:] or ["full", "retain90"]
    for split in splits:
        train(split, device)