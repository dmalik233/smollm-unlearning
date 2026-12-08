import torch
import argparse
import math
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from data import load_tofu, pad_batch
from utils import base_model, hf_repo, set_seed, get_device, load_tokenizer, load_model, save_model

epochs = 5
lr = 5e-5
batch_size = 16
grad_acc = 2
decay=0.01

def train(split, device):

    set_seed(42)

    tokenizer = load_tokenizer()
    samples = load_tofu(split, tokenizer)
    print(f"Loaded {len(samples)} samples of {split}.")
    
    print("Loading model")
    model = load_model(base_model, device, dtype=torch.float32)
    print(f"dtype: {model.dtype} | trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    loader = DataLoader(
        samples, 
        batch_size=batch_size, 
        shuffle=True, 
        collate_fn = lambda b: pad_batch(b, tokenizer.pad_token_id)
    )
    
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

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        type=str,
        default="full",
        choices=["full", "retain90"],
        help="full- finetune on full TOFU, retain90- finetune on 90% of TOFU",
    )
    args = parser.parse_args()

    device = get_device()
    print(f"Using device: {device}")
    train(args.split, device)