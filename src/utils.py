import random
import numpy as np
import torch
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer

base_model = "HuggingFaceTB/SmolLM2-360M-Instruct"
dataset_path = "locuslab/TOFU"
hf_repo = "dmalik233/smollm-unlearning"

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer

def load_model(path, device, branch="main", dtype=torch.bfloat16):
    model = AutoModelForCausalLM.from_pretrained(path, revision=branch, dtype=dtype)
    return model.to(device)

def save_model(model, branch):
    api = HfApi()
    api.create_branch(hf_repo, branch=branch, exist_ok=True)

    model = model.to(device="cpu", dtype=torch.bfloat16)
    model.push_to_hub(hf_repo, revision=branch, commit_message="upload checkpoint")
