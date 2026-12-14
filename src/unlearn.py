import argparse
import torch
import torch.nn.functional as F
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
            alpha=5.0, bs=16, max_steps=250, stop_nll=3.4):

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

            if step % 5 == 0 or step == max_steps:
                nll_forget = nll(model, forget_data, device)
                nll_retain = nll(model, retain_eval, device)
                print(f"Step {step} | forget NLL: {nll_forget:.3f} | retain NLL: {nll_retain:.3f}")

                if nll_forget >= stop_nll or step == max_steps:
                    reason = f"Target forget NLL {stop_nll} reached." if nll_forget >= stop_nll else "Max steps reached."
                    print(reason)
                    print(f"Stopping at step {step}.")
                    return model.eval()


def satga(model, forget_data, retain_data, device, lr=2e-5,
          alpha=1.0, beta=1.0, bs=16, max_steps=200, stop_nll=3.4):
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

            # saturated ascent on forget
            logits = model(input_ids=batch_f["input_ids"], attention_mask=batch_f["attention_mask"], use_cache=False).logits
            shift_logits = logits[:, :-1]
            shift_labels = batch_f["labels"][:, 1:]
            mask = shift_labels != -100

            ce = F.cross_entropy(shift_logits[mask], shift_labels[mask], reduction="none")
            p = torch.exp(-ce.detach())
            loss_f = -((p ** beta) * ce).mean()
            loss_f.backward()
            del logits, shift_logits

            # descent on retain
            loss_r = model(**batch_r, use_cache=False).loss
            (alpha * loss_r).backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            if step % 5 == 0 or step == max_steps:
                nll_forget = nll(model, forget_data, device)
                nll_retain = nll(model, retain_eval, device)
                print(f"Step {step} | forget NLL: {nll_forget:.3f} | retain NLL: {nll_retain:.3f}")

                if nll_forget >= stop_nll or step == max_steps:
                    reason = f"Target forget NLL {stop_nll} reached." if nll_forget >= stop_nll else "Max steps reached."
                    print(reason)
                    print(f"Stopping at step {step}.")
                    return model.eval()


def get_target_names(model):
    names = []
    for name, param in model.named_parameters():
        if param.dim() == 2 and "embed" not in name and "lm_head" not in name:
            names.append(name)
    return names


def get_fisher(model, samples, target_names, device, bs=16):
    loader = DataLoader(samples, batch_size=bs, shuffle=False, collate_fn=pad_batch)
    target_set = set(target_names)
    fisher = {
        name: torch.zeros_like(param)
        for name, param in model.named_parameters()
        if name in target_set
    }

    model.eval()
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        model.zero_grad(set_to_none=True)
        loss = model(**batch, use_cache=False).loss
        loss.backward()

        for name, param in model.named_parameters():
            if name in target_set and param.grad is not None:
                fisher[name] += (param.grad.detach() ** 2) / len(loader)

    model.zero_grad(set_to_none=True)
    return {name: val.cpu() for name, val in fisher.items()}


def fisher_mask(model, forget_data, retain_data, device, lr=2e-5,
                alpha=1.0, p=0.2, bs=16, max_steps=250, stop_nll=3.4):

    target_names = get_target_names(model)
    target_set = set(target_names)

    for name, param in model.named_parameters():
        param.requires_grad_(name in target_set)

    print("Computing Fisher diagonal on forget10...")
    f_forget = get_fisher(model, forget_data, target_names, device, bs)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("Computing Fisher diagonal on retain90...")
    f_retain = get_fisher(model, retain_data, target_names, device, bs)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    flat_r = torch.cat([t.reshape(-1) for t in f_retain.values()]).numpy()
    k_eps = int(0.05 * len(flat_r))
    flat_r.partition(k_eps)
    eps = max(float(flat_r[k_eps]), 1e-12)
    del flat_r

    for name in target_names:
        f_forget[name].div_(f_retain[name] + eps)
    del f_retain

    flat_s = torch.cat([t.reshape(-1) for t in f_forget.values()]).numpy()
    k_top = max(0, min(len(flat_s) - 1, int((1.0 - p) * len(flat_s))))
    flat_s.partition(k_top)
    thresh = float(flat_s[k_top])
    del flat_s

    masks = {name: (f_forget[name] >= thresh).to(device) for name in target_names}
    del f_forget

    active = sum(m.sum().item() for m in masks.values())
    total = sum(m.numel() for m in masks.values())
    print(f"Fisher mask | Trainable: {active:,}/{total:,} weights ({100 * active / total:.2f}%)")

    loader_forget = DataLoader(forget_data, batch_size=bs, shuffle=True, collate_fn=pad_batch)
    loader_retain = DataLoader(retain_data, batch_size=bs, shuffle=True, collate_fn=pad_batch)
    retain_eval = retain_data[:400]

    trainable = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)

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

            for name, param in model.named_parameters():
                if name in masks and param.grad is not None:
                    param.grad[~masks[name]] = 0.0

            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()

            if step % 5 == 0 or step == max_steps:
                nll_forget = nll(model, forget_data, device)
                nll_retain = nll(model, retain_eval, device)
                print(f"Step {step} | forget NLL: {nll_forget:.3f} | retain NLL: {nll_retain:.3f}")

                if nll_forget >= stop_nll or step == max_steps:
                    reason = f"Target forget NLL {stop_nll} reached." if nll_forget >= stop_nll else "Max steps reached."
                    print(reason)
                    print(f"Stopping at step {step}.")
                    for param in model.parameters():
                        param.requires_grad_(True)
                    return model.eval()

def rand_mask(model, forget_data, retain_data, device, lr=2e-5,
              alpha=1.0, p=0.2, bs=16, max_steps=250, stop_nll=3.4):

    target_names = get_target_names(model)
    target_set = set(target_names)

    for name, param in model.named_parameters():
        param.requires_grad_(name in target_set)

    gen = torch.Generator().manual_seed(42)
    masks = {
        name: (torch.rand(param.shape, generator=gen) < p).to(device)
        for name, param in model.named_parameters()
        if name in target_set
    }

    active = sum(m.sum().item() for m in masks.values())
    total = sum(m.numel() for m in masks.values())
    print(f"Random mask | Trainable: {active:,}/{total:,} weights ({100 * active / total:.2f}%)")

    loader_forget = DataLoader(forget_data, batch_size=bs, shuffle=True, collate_fn=pad_batch)
    loader_retain = DataLoader(retain_data, batch_size=bs, shuffle=True, collate_fn=pad_batch)
    retain_eval = retain_data[:400]

    trainable = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)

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

            for name, param in model.named_parameters():
                if name in masks and param.grad is not None:
                    param.grad[~masks[name]] = 0.0

            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()

            if step % 5 == 0 or step == max_steps:
                nll_forget = nll(model, forget_data, device)
                nll_retain = nll(model, retain_eval, device)
                print(f"Step {step} | forget NLL: {nll_forget:.3f} | retain NLL: {nll_retain:.3f}")

                if nll_forget >= stop_nll or step == max_steps:
                    reason = f"Target forget NLL {stop_nll} reached." if nll_forget >= stop_nll else "Max steps reached."
                    print(reason)
                    print(f"Stopping at step {step}.")
                    for param in model.parameters():
                        param.requires_grad_(True)
                    return model.eval()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", type=str, default="grad_asc",
                        choices=["grad_asc", "satga", "fisher_mask", "rand_mask"])
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--p", type=float, default=0.2)
    parser.add_argument("--bs", type=int, default=16)
    parser.add_argument("--max_steps", type=int, default=250)
    parser.add_argument("--stop_nll", type=float, default=3.4)
    parser.add_argument("--branch", type=str, default=None)
    parser.add_argument("--no_save", action="store_true")
    args = parser.parse_args()

    set_seed(42)
    device = get_device()
    tokenizer = load_tokenizer()
    forget_data = load_tofu("forget10", tokenizer)
    retain_data = load_tofu("retain90", tokenizer)

    branch = args.branch or args.method

    model = load_model(hf_repo, device, branch="full", dtype=torch.float32)

    if args.method == "grad_asc":
        model = grad_asc(model, forget_data, retain_data, device,
                         args.lr, args.alpha, args.bs, args.max_steps, args.stop_nll)
    elif args.method == "satga":
        model = satga(model, forget_data, retain_data, device,
                      args.lr, args.alpha, args.beta, args.bs, args.max_steps, args.stop_nll)
    elif args.method == "fisher_mask":
        model = fisher_mask(model, forget_data, retain_data, device,
                            args.lr, args.alpha, args.p, args.bs, args.max_steps, args.stop_nll)

    elif args.method == "rand_mask":
        model = rand_mask(model, forget_data, retain_data, device,
                          args.lr, args.alpha, args.p, args.bs, args.max_steps, args.stop_nll)
                          
    if not args.no_save:
        save_model(model, branch)