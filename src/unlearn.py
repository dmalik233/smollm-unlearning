import argparse
import torch
from torch.utils.data import DataLoader

from data import load_tofu, pad_batch
from utils import hf_repo, set_seed, get_device, load_tokenizer, load_model, save_model


def nll(model, samples, device, bs=16):
    '''
    Negative Log Likelihood
    not named as avg loss to prevent confusion with the true loss objective that has to be 
    minimised for unlearning.
    '''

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


def grad_asc(model, forget_data, retain_data, device, lr=2e-5, 
            alpha=1.0, bs=16, max_steps=80, stop_nll=3.4, eval_every=5):

    '''

    '''

    loader_forget = DataLoader(forget_data, batch_size=bs, shuffle=True, collate_fn=pad_batch)
    loader_retain = DataLoader(retain_data, batch_size=bs, shuffle=True, collate_fn=pad_batch)
    retain_eval = retain_data[:400]

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    nll_forget = nll(model, forget_data, device)
    nll_retain = nll(model, retain_eval, device)
    print(f"Step 0 | forget NLL: {nll_forget:.3f} | retain NLL: {nll_retain:.3f}")

    step = 0
    while True:
        for batch_f, batch_r in zip(loader_forget, loader_retain):
            batch_f = {k: v.to(device) for k, v in batch_f.items()}
            batch_r = {k: v.to(device) for k, v in batch_r.items()}
            step += 1
            model.train()
            optimizer.zero_grad()

            # ascent on forget
            loss_f = -(model(**batch_f, use_cache=False).loss)
            loss_f.backward()

            # descent on retain
            loss_r = model(**batch_r, use_cache=False).loss
            (alpha * loss_r).backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            if step % eval_every == 0 or step == max_steps:
                nll_forget = nll(model, forget_data, device)
                nll_retain = nll(model, retain_eval, device)
                print(f"Step {step} | forget NLL: {nll_forget:.3f} | retain NLL: {nll_retain:.3f}")

                if nll_forget >= stop_nll or step == max_steps:
                    reason = f"Target forget NLL {stop_nll} reached." if nll_forget >= stop_nll else "Max steps reached."
                    print(reason) 
                    print(f"Stopping at step {step}.")
                    return model.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--bs", type=int, default=16)
    parser.add_argument("--max_steps", type=int, default=80)
    parser.add_argument("--stop_nll", type=float, default=3.4)
    parser.add_argument("--branch", type=str, default="graddiff")
    args = parser.parse_args()

    set_seed(42)
    device = get_device()
    tokenizer = load_tokenizer()
    forget_data = load_tofu("forget10", tokenizer)
    retain_data = load_tofu("retain90", tokenizer)

    model = load_model(hf_repo, device, branch="full", dtype=torch.float32)
    model = grad_asc(model, forget_data, retain_data, device,
                     args.lr, args.alpha, args.bs, args.max_steps, args.stop_nll)
    save_model(model, args.branch)