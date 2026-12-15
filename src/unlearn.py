import sys
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import load_tofu, pad_batch
from utils import hf_repo, set_seed, get_device, load_tokenizer, load_model, save_model


stop_nll = 3.6

def nll(model, samples, pad_id, device, bs=16):
    '''
    token weighted -ve log likelihood
    '''

    model.eval()
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(samples), bs):
            batch = pad_batch(samples[i:i + bs], pad_id)
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch, use_cache=False).loss
            n_token = (batch["labels"][:, 1:] != -100).sum().item()
            total_loss += loss.item() * n_token
            total_tokens += n_token
    return total_loss / total_tokens


def grad_asc(model, forget_data, retain_data, retain_eval, pad_id, device, lr=2e-5,
            alpha=5.0, bs=16, max_steps=300, stop_nll=stop_nll):

    collator = lambda b: pad_batch(b, pad_id)
    loader_forget = DataLoader(forget_data, batch_size=bs, shuffle=True, collate_fn=collator)
    loader_retain = DataLoader(retain_data, batch_size=bs, shuffle=True, collate_fn=collator)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    nll_forget = nll(model, forget_data, pad_id, device, bs)
    nll_retain = nll(model, retain_eval, pad_id, device, bs)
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
                nll_forget = nll(model, forget_data, pad_id, device, bs)
                nll_retain = nll(model, retain_eval, pad_id, device, bs)
                print(f"Step {step} | forget NLL: {nll_forget:.3f} | retain NLL: {nll_retain:.3f}")

                if nll_forget >= stop_nll or step == max_steps:
                    reason = f"Target forget NLL {stop_nll} reached." if nll_forget >= stop_nll else "Max steps reached."
                    print(reason)
                    print(f"Stopping at step {step}.")
                    return model.eval()


def satga(model, forget_data, retain_data, retain_eval, pad_id, device, lr=2e-5,
          alpha=1.0, beta=1.0, bs=16, max_steps=250, stop_nll=stop_nll):

    collator = lambda b: pad_batch(b, pad_id)
    loader_forget = DataLoader(forget_data, batch_size=bs, shuffle=True, collate_fn=collator)
    loader_retain = DataLoader(retain_data, batch_size=bs, shuffle=True, collate_fn=collator)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    nll_forget = nll(model, forget_data, pad_id, device, bs)
    nll_retain = nll(model, retain_eval, pad_id, device, bs)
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
            logits = model(
                input_ids=batch_f["input_ids"], 
                attention_mask=batch_f["attention_mask"], 
                use_cache=False).logits
                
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
                nll_forget = nll(model, forget_data, pad_id, device, bs)
                nll_retain = nll(model, retain_eval, pad_id, device, bs)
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


def get_fisher(model, samples, target_names, pad_id, device, bs=1):

    collator = lambda b: pad_batch(b, pad_id)
    loader = DataLoader(samples, batch_size=bs, shuffle=False, collate_fn=collator)
    target_set = set(target_names)
    fisher = {
        name: torch.zeros_like(param)
        for name, param in model.named_parameters()
        if name in target_set
    }
    scale = 1.0/len(loader)

    model.eval()
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        model.zero_grad()
        loss = model(**batch, use_cache=False).loss
        loss.backward()

        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in target_set and param.grad is not None:
                    fisher[name].addcmul_(param.grad, param.grad, value=scale)

    model.zero_grad()
    return {name: val.cpu() for name, val in fisher.items()}


def fisher_mask(model, forget_data, retain_data, retain_fisher, retain_eval, pad_id, device, 
                lr=2e-5, alpha=5.0, p=0.2, bs=16, max_steps=650, stop_nll=stop_nll):

    target_names = get_target_names(model)
    target_set = set(target_names)

    for name, param in model.named_parameters():
        param.requires_grad_(name in target_set)

    print("Computing Fisher diagonal on forget10...")
    f_forget = get_fisher(model, forget_data, target_names, pad_id, device, bs=1)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("Computing Fisher diagonal on retain90...")
    f_retain = get_fisher(model, retain_fisher, target_names, pad_id, device, bs=1)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    flat_f = torch.cat([t.reshape(-1) for t in f_forget.values()]).numpy()
    k5 = int(0.05 * len(flat_f))
    k50 = int(0.50 * len(flat_f))
    k95 = int(0.95 * len(flat_f))
    flat_f.partition((k5, k50, k95))
    f_p5, f_med, f_p95 = float(flat_f[k5]), float(flat_f[k50]), float(flat_f[k95])
    del flat_f

    flat_r = torch.cat([t.reshape(-1) for t in f_retain.values()]).numpy()
    flat_r.partition((k5, k50, k95))
    r_p5, r_med, r_p95 = float(flat_r[k5]), float(flat_r[k50]), float(flat_r[k95])
    del flat_r

    eps = max(r_p5, 1e-30)
    print(f"Fisher f_forget (p5 / med / p95): {f_p5:.3e} / {f_med:.3e} / {f_p95:.3e}")
    print(f"Fisher f_retain (p5 / med / p95): {r_p5:.3e} / {r_med:.3e} / {r_p95:.3e} | eps: {eps:.3e}")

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

    collator = lambda b: pad_batch(b, pad_id)
    loader_forget = DataLoader(forget_data, batch_size=bs, shuffle=True, collate_fn=collator)
    loader_retain = DataLoader(retain_data, batch_size=bs, shuffle=True, collate_fn=collator)

    trainable = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=lr)

    nll_forget = nll(model, forget_data, pad_id, device, bs)
    nll_retain = nll(model, retain_eval, pad_id, device, bs)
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
                nll_forget = nll(model, forget_data, pad_id, device, bs)
                nll_retain = nll(model, retain_eval, pad_id, device, bs)
                print(f"Step {step} | forget NLL: {nll_forget:.3f} | retain NLL: {nll_retain:.3f}")

                if nll_forget >= stop_nll or step == max_steps:
                    reason = f"Target forget NLL {stop_nll} reached." if nll_forget >= stop_nll else "Max steps reached."
                    print(reason)
                    print(f"Stopping at step {step}.")
                    for param in model.parameters():
                        param.requires_grad_(True)
                    return model.eval()

def rand_mask(model, forget_data, retain_data, retain_eval, pad_id, device, lr=2e-5,
              alpha=5.0, p=0.2, bs=16, max_steps=650, stop_nll=stop_nll):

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

    collator = lambda b: pad_batch(b, pad_id)
    loader_forget = DataLoader(forget_data, batch_size=bs, shuffle=True, collate_fn=collator)
    loader_retain = DataLoader(retain_data, batch_size=bs, shuffle=True, collate_fn=collator)

    trainable = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=lr)

    nll_forget = nll(model, forget_data, pad_id, device, bs)
    nll_retain = nll(model, retain_eval, pad_id, device, bs)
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
                nll_forget = nll(model, forget_data, pad_id, device, bs)
                nll_retain = nll(model, retain_eval, pad_id, device, bs)
                print(f"Step {step} | forget NLL: {nll_forget:.3f} | retain NLL: {nll_retain:.3f}")

                if nll_forget >= stop_nll or step == max_steps:
                    reason = f"Target forget NLL {stop_nll} reached." if nll_forget >= stop_nll else "Max steps reached."
                    print(reason)
                    print(f"Stopping at step {step}.")
                    for param in model.parameters():
                        param.requires_grad_(True)
                    return model.eval()

if __name__ == "__main__":
    device = get_device()
    tokenizer = load_tokenizer()
    pad_id = tokenizer.pad_token_id

    forget_data = load_tofu("forget10", tokenizer, include_eos=False)
    retain_no_eos = load_tofu("retain90", tokenizer, include_eos=False)
    retain_eval = retain_no_eos[::10]
    retain_data = load_tofu("retain90", tokenizer, include_eos=True)

    args = sys.argv[1:]
    no_save = "--no_save" in args
    runs = [a for a in args if a != "--no_save"] or ["gradasc", "satga", "fisher", "random"]

    for name in runs:
        print(f"\n-- {name} --")
        set_seed(42)
        model = load_model(hf_repo, device, branch="full", dtype=torch.float32)

        if name == "gradasc":
            model = grad_asc(model, forget_data, retain_data, retain_eval, pad_id, device)
        elif name == "satga":
            model = satga(model, forget_data, retain_data, retain_eval, pad_id, device)
        elif name == "fisher":
            model = fisher_mask(model, forget_data, retain_data, retain_no_eos, retain_eval, pad_id, device)
        elif name == "random":
            model = rand_mask(model, forget_data, retain_data, retain_eval, pad_id, device)
        else:
            raise ValueError(f"Unknown run: {name}")

        if not no_save:
            save_model(model, name)

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "mps":
            torch.mps.empty_cache()