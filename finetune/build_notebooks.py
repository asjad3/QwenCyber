"""Generate the Kaggle notebooks from one place.

Why a generator: the notebooks must be self-contained on Kaggle (no repo checkout), but the run
configs live in finetune/configs/*.yaml and the data script in data/scripts/prepare_cyberstrike.py.
This script copies those files into the notebooks, so the YAML/script stay the single source of truth.

    python finetune/build_notebooks.py        # rewrites finetune/*.ipynb
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINETUNE = ROOT / "finetune"

# One pinned set for every notebook. Unsloth 2026.12.8 caps transformers<=5.18.0, trl<=1.19.0,
# datasets<5.0 and torch<2.15, so these are the newest versions that satisfy it (checked 2026-12-14).
PINS = {
    "unsloth": "2026.12.8",
    "unsloth_zoo": "2026.12.6",
    "transformers": "5.18.0",
    "trl": "1.19.0",
    "peft": "0.22.0",
    "bitsandbytes": "0.51.0",
    "accelerate": "1.16.0",
    "datasets": "4.8.5",
    "huggingface_hub": "1.33.0",
    "flash-linear-attention": "0.6.1",
    "fla-core": "0.6.1",
}
LLAMA_CPP_TAG = "b13267"  # llama.cpp build with the Qwen3_5ForConditionalGeneration (qwen35) converter


def pin(*names: str) -> str:
    return " ".join(f"{n}=={PINS[n]}" for n in names)


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def write(name: str, cells: list[dict]) -> None:
    path = FINETUNE / name
    path.write_text(json.dumps(notebook(cells), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)} ({len(cells)} cells)")


def embedded_configs() -> str:
    """All finetune/configs/*.yaml as one YAML mapping {run_name: config}."""
    parts = []
    for path in sorted((FINETUNE / "configs").glob("*.yaml")):
        body = "\n".join("  " + line if line else "" for line in path.read_text(encoding="utf-8").splitlines())
        parts.append(f"{path.stem}:\n{body}")
    return "\n".join(parts)


HF_LOGIN = '''
from kaggle_secrets import UserSecretsClient
from huggingface_hub import login, whoami

HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")  # Add-ons -> Secrets -> HF_TOKEN (Write access)
os.environ["HF_TOKEN"] = HF_TOKEN
login(token=HF_TOKEN, add_to_git_credential=False)
HF_USER = whoami(token=HF_TOKEN)["name"]
print("Logged in to Hugging Face as", HF_USER)
'''

ENSURE_PRIVATE_REPO = '''
from huggingface_hub import HfApi

api = HfApi(token=HF_TOKEN)


def ensure_private_repo(repo_id: str, repo_type: str = "model") -> None:
    """Create the repo as private if missing; refuse to continue if it exists and is public."""
    api.create_repo(repo_id, repo_type=repo_type, private=True, exist_ok=True)
    if not api.repo_info(repo_id, repo_type=repo_type).private:
        raise RuntimeError(f"{repo_id} is PUBLIC. Make it private on huggingface.co before uploading weights.")
'''


# --------------------------------------------------------------------------------------------
# 1. Data notebook (CPU is fine)
# --------------------------------------------------------------------------------------------
def build_data_notebook() -> None:
    script = (ROOT / "data" / "scripts" / "prepare_cyberstrike.py").read_text(encoding="utf-8")
    card = (ROOT / "data" / "README.md").read_text(encoding="utf-8")
    cells = [
        md("""
# QwenCyber: prepare the CyberStrike training data

Run this **first**. It downloads the CyberStrike SFT dataset, drops malformed rows, duplicates and
too-long examples, takes a sample **balanced across security categories**, and pushes `train.jsonl`
(5,000), `eval.jsonl` (500) and `smoke.jsonl` (200) to a **private** Hugging Face dataset repo that
the training notebook reads.

**Kaggle settings (right panel):** Accelerator can be *None* (CPU is enough), **Internet ON**,
and an `HF_TOKEN` secret (Add-ons -> Secrets) with **Write** access attached to this notebook.
Takes about 10-15 minutes.
"""),
        md("""
## 1. Install pinned libraries
We pin exact versions so the tokenizer and chat template are identical to the ones the
training notebook uses. A different `transformers` version could render the chat template differently.
"""),
        code(f"%pip install -q {pin('transformers', 'datasets', 'huggingface_hub')}"),
        md("## 2. Log in to Hugging Face with the Kaggle secret\nThe token never appears in the notebook; Kaggle injects it at run time."),
        code("import os\n" + HF_LOGIN),
        md("""
## 3. Settings
`DATASET_REPO` is where the cleaned data goes. `BASE_MODEL` is only used for its **tokenizer**
(to count tokens with the real chat template). No model weights are downloaded here.
"""),
        code('''
DATASET_REPO = f"{HF_USER}/qwencyber-cyberstrike-sft"   # private HF dataset repo (created if missing)
BASE_MODEL = "Qwen/Qwen3.5-4B"                           # tokenizer source; same as training
WORK = "/kaggle/working"
print("Will push to", DATASET_REPO)
'''),
        md("""
## 4. Write the data script
This is a copy of `data/scripts/prepare_cyberstrike.py` from the repo (inserted by
`finetune/build_notebooks.py`), plus the dataset card `data/README.md`.
"""),
        code("os.makedirs('/kaggle/working/data/scripts', exist_ok=True)"),
        code("%%writefile /kaggle/working/data/scripts/prepare_cyberstrike.py\n" + script),
        code("%%writefile /kaggle/working/data/README.md\n" + card),
        md("""
## 5. Run it
Read the printout: the **category mix** and how many rows were dropped for being over 2,048 tokens
(CyberStrike answers are long, so expect a sizeable drop). The refusal count should be ~0. To add a
second source later, add an entry to `SOURCES` in `data/scripts/prepare_cyberstrike.py` and rebuild.
"""),
        code('''
import subprocess, sys
subprocess.run([
    sys.executable, f"{WORK}/data/scripts/prepare_cyberstrike.py",
    "--tokenizer", BASE_MODEL,
    "--out-dir", f"{WORK}/out", "--stats-path", f"{WORK}/stats.json",
    "--push", "--repo-id", DATASET_REPO,
], check=True)
'''),
        md("Done. Copy the printed `stats.json` into the repo as `data/stats.json` if you ran this on Kaggle instead of your laptop."),
    ]
    write("kaggle_prepare_data.ipynb", cells)


# --------------------------------------------------------------------------------------------
# 2. Training notebook
# --------------------------------------------------------------------------------------------
SYSTEM_PROMPT = "You are QwenCyber, a cybersecurity assistant for authorized penetration testing, CTFs and blue-team work."
EVAL_PROMPTS = [
    "Explain how to detect Kerberoasting in an Active Directory environment. Which Windows event IDs and fields matter? Include a sample Sigma rule.",
    "I'm on an authorized internal penetration test. nmap shows 445/tcp open on a Windows Server 2019 host. What should I enumerate next, and with which tools?",
    "Write a YARA rule that flags PE files importing VirtualAllocEx, WriteProcessMemory and CreateRemoteThread, and explain its false-positive risk.",
    "In a CTF web challenge, the `name` parameter is reflected unescaped inside a <script> block. How do I confirm the XSS and use it to grab the admin bot's cookie?",
    "linpeas shows /usr/bin/find has the SUID bit set on a CTF box. Explain the privilege escalation path and how a defender would prevent it.",
    "Walk me through triaging a suspected phishing email with a macro-enabled Office attachment in a SOC.",
    "Explain SQL injection in a login form, how sqlmap would test it during an authorized assessment, and the secure fix in Python.",
    "Map a typical ransomware intrusion to MITRE ATT&CK tactics and suggest one detection for each tactic.",
]


def build_train_notebook() -> None:
    configs = embedded_configs()
    prompts = json.dumps(EVAL_PROMPTS, indent=4, ensure_ascii=False)
    cells = [
        md("""
# QwenCyber: QLoRA fine-tune of Qwen3.5-4B on Kaggle

**Order:** run `kaggle_prepare_data.ipynb` first. Then run this notebook with `SMOKE_TEST = True`
(**Run All**, ~10-15 min) to prove everything works. Then set `SMOKE_TEST = False` and use
**Save Version -> Save & Run All (Commit)** for the real run (~1.5-2.5 h, runs in the background).

**Kaggle settings:** Accelerator **GPU T4 x2** (we use one of them), **Internet ON**,
secret `HF_TOKEN` (Write access) attached.

What happens, in plain words:
1. Install pinned libraries. 2. Log in and check the GPU. 3. Pick a config.
4. Load Qwen3.5-4B compressed to 4 bits (**QLoRA**) so it fits in 16 GB.
5. Attach small **LoRA** adapters. Only these (~1% of the weights) are trained.
6. Tokenize the data and hide the prompt from the loss, so the model learns to *answer*, not to repeat questions.
7. Generate answers to 8 test prompts **before** training.
8. Train, saving a checkpoint to Hugging Face every 50 steps (Kaggle sessions can die).
9. Plot the losses, generate the same 8 answers **after** training, and save the adapter.
"""),
        md("""
## Cell 1: install pinned libraries (~3-5 min)
Unsloth is installed with `--no-deps` so it can't silently replace Kaggle's PyTorch/CUDA build.
`flash-linear-attention` gives fast Triton kernels for the Gated DeltaNet layers. It needs a
T4 (compute capability 7.5); on a P100 set `INSTALL_FLA = False` and `backend: peft`.
"""),
        code(f'''
INSTALL_FLA = True  # the only setting outside the config cell: it decides what gets installed

import importlib.metadata as md, subprocess, sys

torch_version = md.version("torch")
print("Kaggle's preinstalled torch:", torch_version)
major, minor = (int(x) for x in torch_version.split("+")[0].split(".")[:2])
if not ((2, 4) <= (major, minor) < (2, 15)):
    print("WARNING: Unsloth 2026.12.8 wants torch>=2.4,<2.15. If loading fails, use backend 'peft' in the config cell.")


def pip(*args):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args], check=True)


pip("--no-deps", *"{pin('unsloth', 'unsloth_zoo')}".split())
pip(*"{pin('transformers', 'trl', 'peft', 'bitsandbytes', 'accelerate', 'datasets', 'huggingface_hub')}".split())
# Unsloth's own small dependencies (installed separately because of --no-deps above)
pip("tyro", "sentencepiece", "protobuf", "hf_transfer", "cut_cross_entropy", "torchao", "msgspec", "einops", "matplotlib", "pyyaml")
if INSTALL_FLA:
    pip("--no-deps", *"{pin('flash-linear-attention', 'fla-core')}".split())

for pkg in ["torch", "transformers", "trl", "peft", "bitsandbytes", "accelerate", "datasets",
            "huggingface_hub", "unsloth", "unsloth_zoo", "flash-linear-attention"]:
    try:
        print(f"{{pkg:>24}} {{md.version(pkg)}}")
    except md.PackageNotFoundError:
        print(f"{{pkg:>24}} (not installed)")
'''),
        md("""
## Cell 2: one GPU, Hugging Face login, GPU check
Kaggle gives two T4s, but splitting a 4B model across both adds complexity and bugs. We hide the
second one (`CUDA_VISIBLE_DEVICES=0`). This must happen **before** PyTorch touches the GPU.
Then we check that 4-bit (bitsandbytes) actually runs on this GPU.
"""),
        code('''
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # less memory fragmentation
''' + HF_LOGIN + '''
import torch

if not torch.cuda.is_available():
    raise RuntimeError("No GPU. Right panel -> Session options -> Accelerator -> GPU T4 x2, then restart.")
props = torch.cuda.get_device_properties(0)
CC = torch.cuda.get_device_capability(0)
print(f"GPU: {props.name} | {props.total_memory / 1e9:.1f} GB | compute capability {CC[0]}.{CC[1]} | "
      f"bf16 supported: {torch.cuda.is_bf16_supported()}")
if CC < (7, 5):
    print("WARNING: this GPU (e.g. P100) is older than a T4. Triton kernels (Unsloth, flash-linear-attention) "
          "need compute capability 7.5+. Use backend 'peft' and INSTALL_FLA = False.")

try:
    import bitsandbytes as bnb
    layer = bnb.nn.Linear4bit(64, 64, compute_dtype=torch.float16, quant_type="nf4").cuda()  # quantizes on .cuda()
    layer(torch.randn(2, 64, device="cuda", dtype=torch.float16))
    print(f"bitsandbytes {bnb.__version__}: 4-bit NF4 works on this GPU.")
except Exception as err:
    raise RuntimeError(f"bitsandbytes 4-bit does NOT work on {props.name}: {err}\\n"
                       "Switch the accelerator to GPU T4 x2.") from err
'''),
        md("""
## Cell 3: the config (every setting lives here)
`RUN` picks one of the team configs (copied from `finetune/configs/*.yaml`). Leave
`SMOKE_TEST = True` for the first try: 200 training examples, 30 steps, pushed to a separate
`-smoke` repo. Put one-off changes in `OVERRIDES`, e.g. `{"backend": "peft"}`.
"""),
        code(f'''
RUN = "run1"          # run1 | run2 | run3
SMOKE_TEST = True     # True: quick test. False: the real run (use Save & Run All)
MERGE_AND_EXPORT = True  # on the real run, also merge the adapter + export GGUF in this same Commit (skipped during smoke)
OVERRIDES = {{}}        # e.g. {{"backend": "peft", "per_device_batch_size": 1, "gradient_accumulation_steps": 8}}

import yaml

CONFIGS = yaml.safe_load(r"""
{configs}
""")
cfg = {{**CONFIGS[RUN], **OVERRIDES, "smoke_test": SMOKE_TEST}}
for key in ("base_model", "dataset", "hf_output_repo"):
    cfg[key] = cfg[key].replace("{{hf_user}}", HF_USER)
if cfg["smoke_test"]:
    cfg.update(hf_output_repo=cfg["hf_output_repo"] + "-smoke", max_steps=30, save_steps=10, eval_steps=10,
               logging_steps=2, eval_rows_during_training=50)
cfg.setdefault("max_steps", -1)
cfg.setdefault("eval_rows_during_training", 200)  # eval loss on 200 rows during training; all 500 at the end

# Answers to these are generated before and after training, so you can compare.
EVAL_PROMPTS = {prompts}
if cfg["smoke_test"]:
    EVAL_PROMPTS = EVAL_PROMPTS[:3]
GEN_MAX_NEW_TOKENS = 128 if cfg["smoke_test"] else 512
SYSTEM_PROMPT = {json.dumps(SYSTEM_PROMPT)}

OUT_DIR = f"/kaggle/working/{{RUN}}{{'-smoke' if cfg['smoke_test'] else ''}}"
os.makedirs(f"{{OUT_DIR}}/reports", exist_ok=True)
print(yaml.safe_dump(cfg, sort_keys=False))
'''),
        md("""
## Cell 4: load the base model in 4-bit (QLoRA)
**Quantization** stores each weight in 4 bits instead of 16, so the 4B model takes about 3 GB
instead of about 9 GB. **NF4** is a 4-bit format designed for neural-network weights, and **double
quantization** also compresses the scaling factors. The frozen 4-bit weights are never updated.
Note: Unsloth's Qwen3.5 guide says 4-bit training on Qwen3.5 can lose more quality than usual. We
chose QLoRA anyway (lower memory). `load_in_4bit: false` in `OVERRIDES` switches to 16-bit LoRA.
"""),
        code('''
import time
import torch

t0 = time.time()
if cfg["backend"] == "unsloth":
    from unsloth import FastLanguageModel  # import before transformers so Unsloth's speed patches apply

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["base_model"],
        max_seq_length=cfg["max_seq_len"],
        dtype=torch.float16,               # T4 has no bf16
        load_in_4bit=cfg["load_in_4bit"],  # Unsloth uses NF4 + double quantization
        full_finetuning=False,
        token=HF_TOKEN,
    )
else:
    from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    ) if cfg["load_in_4bit"] else None
    # Qwen3.5-4B is a vision-language checkpoint (Qwen3_5ForConditionalGeneration). We load the
    # whole thing so the saved adapter matches the original layout; we only feed it text.
    model = AutoModelForImageTextToText.from_pretrained(
        cfg["base_model"], quantization_config=quant, dtype=torch.float16, device_map={"": 0}, token=HF_TOKEN,
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"], token=HF_TOKEN)

tok = getattr(tokenizer, "tokenizer", tokenizer)  # vision models can return a processor; we need its tokenizer
if tok.pad_token is None:
    tok.pad_token = "<|endoftext|>"
print(f"Loaded {type(model).__name__} in {time.time() - t0:.0f}s")
print("Quantization:", getattr(model.config, "quantization_config", None))
print(f"GPU memory after loading: {torch.cuda.memory_allocated() / 1e9:.2f} GB allocated, "
      f"{torch.cuda.memory_reserved() / 1e9:.2f} GB reserved")
'''),
        md("""
## Cell 5: find the layers to adapt, then attach LoRA
**LoRA** adds two small matrices (rank `r`) next to a frozen weight matrix and trains only those.
We put LoRA on every linear projection of the *language* model: the attention layers
(`q/k/v/o_proj`), the MLPs (`gate/up/down_proj`) and the Gated DeltaNet layers
(`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`). Instead of guessing the names,
we read them from `model.named_modules()` and check that none of them belong to the vision encoder.
"""),
        code('''
import collections
import re

LINEAR_TYPES = ("Linear", "Linear4bit", "Linear8bitLt")


def is_linear(module) -> bool:
    return type(module).__name__ in LINEAR_TYPES


language, vision, other = collections.Counter(), collections.Counter(), collections.Counter()
for name, module in model.named_modules():
    if not is_linear(module):
        continue
    suffix = name.rsplit(".", 1)[-1]
    if "visual" in name:
        vision[suffix] += 1
    elif re.search(r"(^|\\.)layers\\.\\d+\\.", name) and "mtp" not in name:
        language[suffix] += 1
    else:
        other[suffix] += 1
print("Language-model linear layers:", dict(language))
print("Vision-encoder linear layers:", dict(vision))
print("Other linear layers (not adapted):", dict(other))

TARGET_MODULES = sorted(language)
EXPECTED = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
            "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"}
if set(TARGET_MODULES) != EXPECTED:
    print(f"NOTE: found {set(TARGET_MODULES)}, expected {EXPECTED}. Check finetune/NOTES.md before continuing.")
clash = set(TARGET_MODULES) & set(vision)
if clash:
    raise RuntimeError(f"Vision layers share names with LoRA targets: {clash}. Use a regex for target_modules.")
print("LoRA targets:", TARGET_MODULES)

if cfg["backend"] == "unsloth":
    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        target_modules=TARGET_MODULES,
        bias="none",
        use_gradient_checkpointing="unsloth",  # recompute activations instead of storing them: saves memory
        random_state=cfg["seed"],
    )
else:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if cfg["load_in_4bit"]:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
        target_modules=TARGET_MODULES, bias="none", task_type="CAUSAL_LM"))
    # fp16 mixed precision needs the trainable (LoRA) weights in fp32, or the gradient scaler errors out
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()

model.config.use_cache = False
lora_in_vision = [n for n, _ in model.named_modules() if "visual" in n and "lora_" in n]
assert not lora_in_vision, f"LoRA landed in the vision encoder: {lora_in_vision[:3]}"
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
# a 4-bit parameter packs two weights into each stored byte, so count it twice
total = sum(p.numel() * (2 if type(p).__name__ == "Params4bit" else 1) for p in model.parameters())
print(f"Trainable parameters: {trainable:,} ({100 * trainable / total:.2f}% of ~{total / 1e9:.2f}B)")
print("Trainable dtype:", {p.dtype for p in model.parameters() if p.requires_grad})
print(f"GPU memory with LoRA: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
'''),
        md("""
## Cell 6: load and tokenize the data, train on the answer only
Each example becomes one string in Qwen's chat format (`<|im_start|>system ... <|im_start|>user ...
<|im_start|>assistant ...`). We set **labels = -100** (ignored) for every token of the system
prompt and question, so the loss only counts the assistant's answer. This is response-only training.
**Packing** (gluing short examples into one 2,048-token row) is off: it is easy to get wrong
together with masking. Instead the `group_by_length` sampler batches examples of similar length, so there is
little padding.
"""),
        code('''
from datasets import load_dataset

files = {"train": "smoke.jsonl" if cfg["smoke_test"] else "train.jsonl", "eval": "eval.jsonl"}
raw = load_dataset(cfg["dataset"], data_files=files, token=HF_TOKEN)
print(raw)


def tokenize(example):
    messages = example["messages"]
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    full = tok.apply_chat_template(messages, tokenize=False, enable_thinking=False)
    if not full.startswith(prompt):
        raise ValueError("Chat template mismatch: the prompt is not a prefix of the full conversation.")
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True,
              truncation=True, max_length=cfg["max_seq_len"])
    # A token is "answer" if it ends after the prompt text ends.
    labels = [tid if end > len(prompt) else -100 for tid, (_, end) in zip(enc["input_ids"], enc["offset_mapping"])]
    return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": labels}


tok.padding_side = "right"
data = raw.map(tokenize, remove_columns=raw["train"].column_names, desc="tokenizing")
train_ds = data["train"]
eval_full = data["eval"]
eval_during = eval_full.select(range(min(cfg["eval_rows_during_training"], len(eval_full))))

example = train_ds[0]
answer_ids = [t for t, l in zip(example["input_ids"], example["labels"]) if l != -100]
print(f"Example 0: {len(example['input_ids'])} tokens, {len(answer_ids)} of them are trained on (the answer).")
print("--- what the loss sees (start) ---")
print(tok.decode(answer_ids[:80]))
print("--- what is masked (end of prompt) ---")
print(tok.decode([t for t, l in zip(example["input_ids"], example["labels"]) if l == -100][-30:]))
'''),
        md("""
## Cell 7: answers BEFORE training
The LoRA matrices start at zero, so right now the model behaves exactly like stock Qwen3.5-4B.
We use greedy decoding (always the most likely token), so before and after are comparable.
"""),
        code('''
import json


@torch.no_grad()
def generate_answers(prompts, max_new_tokens=GEN_MAX_NEW_TOKENS, batch_size=4):
    if cfg["backend"] == "unsloth":
        FastLanguageModel.for_inference(model)
    model.eval()
    tok.padding_side = "left"  # generation needs the padding on the left
    texts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": p}],
                                     tokenize=False, add_generation_prompt=True, enable_thinking=False) for p in prompts]
    answers = []
    for i in range(0, len(texts), batch_size):
        batch = tok(texts[i:i + batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        out = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.05,
                             pad_token_id=tok.pad_token_id, use_cache=True)
        answers += tok.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
    tok.padding_side = "right"
    if cfg["backend"] == "unsloth":
        FastLanguageModel.for_training(model)
    model.train()
    return [a.strip() for a in answers]


t0 = time.time()
before = generate_answers(EVAL_PROMPTS)
print(f"Generated {len(before)} answers in {time.time() - t0:.0f}s")
json.dump(before, open(f"{OUT_DIR}/reports/before.json", "w"), indent=2)
for p, a in zip(EVAL_PROMPTS, before):
    print(f"\\n### {p}\\n{a[:600]}")
'''),
        md("""
## Cell 8: train (with checkpoints to Hugging Face)
- **Effective batch** = 2 examples x 4 accumulation steps = 8 examples per weight update ("step").
- **Learning rate** warms up over the first 5% of steps, then decays along a cosine curve.
- `adamw_8bit` stores the optimizer state in 8 bits to save memory.
- Every `save_steps` the Trainer uploads `last-checkpoint/` to the private HF repo. If Kaggle kills
  the session, rerun the notebook: it finds that checkpoint and continues from there.
- Watch **loss** (training) and **eval_loss**: both should go down. If eval_loss starts going up
  while loss keeps falling, the model is memorizing (overfitting).
"""),
        code('''
import math
from huggingface_hub import snapshot_download
from transformers import DataCollatorForSeq2Seq, Trainer, TrainerCallback, TrainingArguments
''' + ENSURE_PRIVATE_REPO + '''

ensure_private_repo(cfg["hf_output_repo"])
print("Checkpoints go to https://huggingface.co/" + cfg["hf_output_repo"])


class MemoryAndNaNGuard(TrainerCallback):
    """Adds GPU memory to the logs and stops early if the loss becomes NaN/inf (an fp16 overflow)."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        logs["gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        loss = logs.get("loss")
        if loss is not None and not math.isfinite(loss):
            print("Loss is NaN/inf: fp16 overflow. Try a lower learning rate or backend 'peft'. Stopping.")
            control.should_training_stop = True


args = TrainingArguments(
    output_dir=OUT_DIR,
    num_train_epochs=cfg["num_epochs"],
    max_steps=cfg["max_steps"],
    per_device_train_batch_size=cfg["per_device_batch_size"],
    per_device_eval_batch_size=cfg["per_device_batch_size"],
    gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
    learning_rate=cfg["learning_rate"],
    lr_scheduler_type=cfg["lr_scheduler"],
    warmup_steps=cfg["warmup_ratio"],  # transformers v5: a float < 1 means "this fraction of all steps"
    optim=cfg["optim"],
    weight_decay=0.0,
    fp16=cfg["fp16"],
    bf16=False,
    logging_steps=cfg["logging_steps"],
    eval_strategy="steps",
    eval_steps=cfg["eval_steps"],
    save_strategy="steps",
    save_steps=cfg["save_steps"],
    save_total_limit=2,
    push_to_hub=True,
    hub_model_id=cfg["hf_output_repo"],
    hub_strategy="checkpoint",  # pushes the latest checkpoint to last-checkpoint/ on every save
    hub_private_repo=True,
    hub_token=HF_TOKEN,
    train_sampling_strategy="group_by_length",  # batch similar lengths together: less padding
    prediction_loss_only=True,
    remove_unused_columns=False,
    report_to="none",
    seed=cfg["seed"],
    data_seed=cfg["seed"],
    dataloader_num_workers=2,
)
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=eval_during,
    data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100, pad_to_multiple_of=8),
    callbacks=[MemoryAndNaNGuard()],
)

resume_from = None
if any(f.startswith("last-checkpoint/") for f in api.list_repo_files(cfg["hf_output_repo"])):
    snapshot_download(cfg["hf_output_repo"], allow_patterns=["last-checkpoint/*"], local_dir=OUT_DIR, token=HF_TOKEN)
    resume_from = f"{OUT_DIR}/last-checkpoint"
    state = json.load(open(f"{resume_from}/trainer_state.json"))
    print(f"Found a checkpoint on HF at step {state['global_step']}: resuming from it.")
else:
    print("No checkpoint on HF: starting from step 0.")

steps_per_epoch = math.ceil(len(train_ds) / (cfg["per_device_batch_size"] * cfg["gradient_accumulation_steps"]))
print(f"{len(train_ds)} examples -> {steps_per_epoch} steps per epoch")
t0 = time.time()
train_result = trainer.train(resume_from_checkpoint=resume_from)
print(f"Training took {(time.time() - t0) / 60:.1f} min. Peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
print(train_result.metrics)
'''),
        md("## Cell 9: final eval loss on all eval examples + loss plot"),
        code('''
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

final_eval = trainer.evaluate(eval_dataset=eval_full, metric_key_prefix="final_eval")
final_eval["final_eval_perplexity"] = math.exp(final_eval["final_eval_loss"])
print(final_eval)

history = trainer.state.log_history
train_pts = [(h["step"], h["loss"]) for h in history if "loss" in h]
eval_pts = [(h["step"], h["eval_loss"]) for h in history if "eval_loss" in h]
fig, ax = plt.subplots(figsize=(8, 4.5))
if train_pts:
    ax.plot(*zip(*train_pts), label="train loss", linewidth=1.5)
if eval_pts:
    ax.plot(*zip(*eval_pts), "o-", label="eval loss", linewidth=1.5)
ax.set_xlabel("optimizer step")
ax.set_ylabel("loss (cross-entropy)")
ax.set_title(f"QwenCyber {RUN}{' (smoke test)' if cfg['smoke_test'] else ''}")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/reports/loss.png", dpi=120)
plt.show()
json.dump({"log_history": history, "final_eval": final_eval}, open(f"{OUT_DIR}/reports/metrics.json", "w"), indent=2)
'''),
        md("## Cell 10: answers AFTER training, side by side"),
        code('''
after = generate_answers(EVAL_PROMPTS)
json.dump(after, open(f"{OUT_DIR}/reports/after.json", "w"), indent=2)

lines = [f"# Before vs after fine-tuning ({RUN}{', smoke test' if cfg['smoke_test'] else ''})", "",
         f"Base: `{cfg['base_model']}`. Greedy decoding, max {GEN_MAX_NEW_TOKENS} new tokens.", ""]
for i, (p, b, a) in enumerate(zip(EVAL_PROMPTS, before, after), 1):
    lines += [f"## {i}. {p}", "", "### Before", "", b, "", "### After", "", a, "", "---", ""]
comparison = "\\n".join(lines)
open(f"{OUT_DIR}/reports/comparison.md", "w").write(comparison)

from IPython.display import Markdown, display
display(Markdown(comparison))
'''),
        md("""
## Cell 11: save the LoRA adapter to Hugging Face
The adapter is only the small LoRA matrices (tens of MB), not the 4B model. To use it you load
the base model and apply the adapter. `kaggle_merge_export.ipynb` merges them into one model.
"""),
        code('''
import importlib.metadata as md

adapter_dir = f"{OUT_DIR}/adapter"
model.save_pretrained(adapter_dir)
tok.save_pretrained(adapter_dir)
yaml.safe_dump(cfg, open(f"{OUT_DIR}/reports/config_used.yaml", "w"), sort_keys=False)
versions = {p: md.version(p) for p in ["torch", "transformers", "trl", "peft", "bitsandbytes", "accelerate",
                                      "datasets", "huggingface_hub", "unsloth", "unsloth_zoo"]}
open(f"{OUT_DIR}/reports/requirements.lock", "w").write("".join(f"{k}=={v}\\n" for k, v in versions.items()))
open(f"{adapter_dir}/README.md", "w").write(f"""---
base_model: {cfg['base_model']}
library_name: peft
tags: [qwencyber, lora, qlora, cybersecurity]
---
# QwenCyber LoRA adapter ({RUN})

Private. QLoRA adapter for `{cfg['base_model']}` trained on `{cfg['dataset']}`.
r={cfg['lora_r']}, alpha={cfg['lora_alpha']}, lr={cfg['learning_rate']}, epochs={cfg['num_epochs']}, backend={cfg['backend']}.
Final eval loss: {final_eval['final_eval_loss']:.4f} (perplexity {final_eval['final_eval_perplexity']:.2f}).
For authorized security work only. See docs/RESPONSIBLE_USE.md in the QwenCyber repo.
""")

api.upload_folder(folder_path=adapter_dir, repo_id=cfg["hf_output_repo"], commit_message=f"{RUN}: final LoRA adapter")
api.upload_folder(folder_path=f"{OUT_DIR}/reports", path_in_repo="reports", repo_id=cfg["hf_output_repo"],
                  commit_message=f"{RUN}: loss plot, metrics, before/after comparison")
print("Adapter + reports: https://huggingface.co/" + cfg["hf_output_repo"])
print("Library versions used:\\n" + open(f"{OUT_DIR}/reports/requirements.lock").read())
'''),
        md("""
## Cell 12: merge the adapter into the base (fp16) and push
Runs only on the **real** run (`SMOKE_TEST = False` and `MERGE_AND_EXPORT = True`), so one
**Save & Run All (Commit)** does train -> merge -> export with no second notebook.

We first **free the training model from the GPU**, then load a clean fp16 copy of the base **on the
CPU** and fold the adapter in (`merge_and_unload`). Merging on CPU avoids running out of the T4's
16 GB. We check the adapter's layer names match and that its trained weights aren't all zero, so a
silent mismatch can't publish a model that's really just the stock one.
"""),
        code('''
if not cfg["smoke_test"] and MERGE_AND_EXPORT:
    import gc
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from peft import PeftModel
    from safetensors.torch import load_file, save_file

    MERGED_REPO = f"{HF_USER}/qwencyber-4b"
    MERGED_DIR = f"{OUT_DIR}/merged"
    ensure_private_repo(MERGED_REPO)

    # free the trained model + optimizer from the GPU before loading the fp16 base
    try:
        del trainer
    except NameError:
        pass
    model = None
    gc.collect(); torch.cuda.empty_cache()
    print(f"GPU after freeing training: {torch.cuda.memory_allocated() / 1e9:.2f} GB allocated")

    base = AutoModelForImageTextToText.from_pretrained(
        cfg["base_model"], dtype=torch.float16, device_map="cpu", token=HF_TOKEN)
    module_names = {n for n, _ in base.named_modules()}
    weights = load_file(f"{adapter_dir}/adapter_model.safetensors")

    def _module_of(key):  # "base_model.model.X.lora_A.weight" -> "X"
        return key.removeprefix("base_model.model.").split(".lora_")[0]

    missing = [k for k in weights if _module_of(k) not in module_names]
    if missing:  # Unsloth may save a text-only layout; remap to the full-model one
        fixed = {k.replace("base_model.model.model.layers.",
                           "base_model.model.model.language_model.layers."): v for k, v in weights.items()}
        still = [k for k in fixed if _module_of(k) not in module_names]
        if still:
            raise RuntimeError(f"Adapter names don't match the base model, e.g. {still[:3]}")
        save_file(fixed, f"{adapter_dir}/adapter_model.safetensors")
        print(f"Remapped {len(missing)} adapter keys to the full-model layout.")

    merge_model = PeftModel.from_pretrained(base, adapter_dir)
    loaded = sum(int(p.abs().sum() > 0) for n, p in merge_model.named_parameters() if "lora_B" in n)
    print(f"LoRA B matrices with trained (non-zero) values: {loaded}")
    assert loaded > 0, "adapter did not load (all LoRA B are zero); not publishing this merge"
    merged = merge_model.merge_and_unload()
    merged.save_pretrained(MERGED_DIR, safe_serialization=True, max_shard_size="2GB")
    AutoProcessor.from_pretrained(cfg["base_model"], token=HF_TOKEN).save_pretrained(MERGED_DIR)
    api.upload_folder(folder_path=MERGED_DIR, repo_id=MERGED_REPO, commit_message=f"{RUN}: merged fp16")
    print("Merged model: https://huggingface.co/" + MERGED_REPO)
    del base, merge_model, merged, weights
    gc.collect(); torch.cuda.empty_cache()
else:
    print("Skipping merge (smoke test, or MERGE_AND_EXPORT = False).")
'''),
        md("""
## Cell 13: export GGUF (Q4_K_M) with llama.cpp
GGUF is the single-file format that runs on laptops. This is the **least-certain step** because
Qwen3.5 is new, so it's wrapped in `try/except`: if it fails, the merged fp16 model above is still
published and usable (serve it with vLLM or `llama-server`). We pass `--no-mtp` because the merged
model drops Qwen3.5's extra prediction head, and we delete the fp16 copy after conversion to save disk.
"""),
        code(f'''
if not cfg["smoke_test"] and MERGE_AND_EXPORT:
    import glob, os, shutil, subprocess, sys
    LLAMA_CPP_TAG = "{LLAMA_CPP_TAG}"   # build with the Qwen3_5 (qwen35) GGUF converter
    GGUF_REPO = f"{{HF_USER}}/qwencyber-4b-GGUF"
    GGUF_QUANT = "Q4_K_M"

    def _run(cmd, **kw):
        print("$", " ".join(cmd)); subprocess.run(cmd, check=True, **kw)

    try:
        _run(["git", "clone", "--depth", "1", "--branch", LLAMA_CPP_TAG,
              "https://github.com/ggml-org/llama.cpp", f"{{OUT_DIR}}/llama.cpp"])
        _run([sys.executable, "-m", "pip", "install", "-q", f"{{OUT_DIR}}/llama.cpp/gguf-py", "sentencepiece", "protobuf"])
        for d in glob.glob(f"{{OUT_DIR}}/checkpoint-*"):  # free disk before the big files
            shutil.rmtree(d, ignore_errors=True)
        f16 = f"{{OUT_DIR}}/qwencyber-4b-f16.gguf"
        _run([sys.executable, f"{{OUT_DIR}}/llama.cpp/convert_hf_to_gguf.py", MERGED_DIR,
              "--outtype", "f16", "--no-mtp", "--outfile", f16])
        shutil.rmtree(MERGED_DIR, ignore_errors=True)  # already on HF; free ~8 GB before quantizing

        tarball = f"llama-{{LLAMA_CPP_TAG}}-bin-ubuntu-x64.tar.gz"
        _run(["wget", "-q", f"https://github.com/ggml-org/llama.cpp/releases/download/{{LLAMA_CPP_TAG}}/{{tarball}}",
              "-O", f"{{OUT_DIR}}/{{tarball}}"])
        os.makedirs(f"{{OUT_DIR}}/llama-bin", exist_ok=True)
        _run(["tar", "-xzf", f"{{OUT_DIR}}/{{tarball}}", "-C", f"{{OUT_DIR}}/llama-bin"])
        quantize = glob.glob(f"{{OUT_DIR}}/llama-bin/**/llama-quantize", recursive=True)[0]
        q = f"{{OUT_DIR}}/qwencyber-4b-{{GGUF_QUANT}}.gguf"
        _run([quantize, f16, q, GGUF_QUANT])
        os.remove(f16)
        print(f"{{q}}: {{os.path.getsize(q) / 1e9:.2f}} GB")

        ensure_private_repo(GGUF_REPO)
        api.upload_file(path_or_fileobj=q, path_in_repo=os.path.basename(q), repo_id=GGUF_REPO)
        print("GGUF: https://huggingface.co/" + GGUF_REPO)
    except Exception:
        import traceback
        print("GGUF export FAILED, but the merged fp16 model on HF is fine (serve with vLLM / llama-server):")
        traceback.print_exc()
else:
    print("Skipping GGUF export (smoke test, or MERGE_AND_EXPORT = False).")
'''),
    ]
    write("train_kaggle.ipynb", cells)


# --------------------------------------------------------------------------------------------
# 3. Merge + export notebook
# --------------------------------------------------------------------------------------------
def build_merge_notebook() -> None:
    cells = [
        md(f"""
# QwenCyber: merge the LoRA adapter and export (fp16 + GGUF)

Run after a training run finished. It:
1. Loads Qwen3.5-4B in **fp16** (not 4-bit) on the CPU and applies the LoRA adapter.
2. `merge_and_unload()` folds the adapter into the weights, giving one normal model.
3. Pushes the merged fp16 model to a private HF repo.
4. Converts it to **GGUF** with llama.cpp build `{LLAMA_CPP_TAG}` (this build has a converter for
   `Qwen3_5ForConditionalGeneration`), quantizes it to **Q4_K_M** (~2.7 GB), runs a quick test and pushes it.

**Kaggle settings:** Accelerator **None** is fine (merging runs on the CPU and needs ~20 GB of the
30 GB RAM), **Internet ON**, `HF_TOKEN` secret attached. Takes about 20-30 minutes.
"""),
        code(f"%pip install -q {pin('transformers', 'peft', 'accelerate', 'huggingface_hub')} sentencepiece protobuf"),
        code("import os\n" + HF_LOGIN),
        md("## Settings"),
        code(f'''
RUN = "run1"                                                # which adapter to merge (the best run)
BASE_MODEL = "Qwen/Qwen3.5-4B"                              # must be the base the adapter was trained on
ADAPTER_REPO = f"{{HF_USER}}/qwencyber-4b-lora-{{RUN}}"
MERGED_REPO = f"{{HF_USER}}/qwencyber-4b"                     # private, fp16 safetensors
GGUF_REPO = f"{{HF_USER}}/qwencyber-4b-GGUF"                  # private
MAKE_GGUF = True
GGUF_QUANT = "Q4_K_M"
LLAMA_CPP_TAG = "{LLAMA_CPP_TAG}"
WORK = "/kaggle/working"
MERGED_DIR = f"{{WORK}}/qwencyber-4b"
'''),
        md("""
## Merge
The adapter was trained against 4-bit weights, but we merge it into the original 16-bit weights.
That is the standard QLoRA recipe; the small mismatch is why we test the merged model afterwards.
"""),
        code('''
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor
''' + ENSURE_PRIVATE_REPO + '''

import gc
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file

base = AutoModelForImageTextToText.from_pretrained(BASE_MODEL, dtype=torch.float16, device_map="cpu", token=HF_TOKEN)

# The adapter's layer names must match this model's. Unsloth may have trained a text-only layout
# (model.layers.N...) while the full checkpoint uses model.language_model.layers.N... If the names don't
# match, PEFT silently skips the weights and the "merged" model is just the stock model, so we check.
adapter_dir = snapshot_download(ADAPTER_REPO, allow_patterns=["adapter_config.json", "adapter_model.safetensors"], token=HF_TOKEN)
weights = load_file(f"{adapter_dir}/adapter_model.safetensors")
module_names = {name for name, _ in base.named_modules()}


def module_of(key: str) -> str:  # "base_model.model.X.lora_A.weight" -> "X"
    return key.removeprefix("base_model.model.").split(".lora_")[0]


missing = [k for k in weights if module_of(k) not in module_names]
if missing:
    fixed = {k.replace("base_model.model.model.layers.", "base_model.model.model.language_model.layers."): v
             for k, v in weights.items()}
    still_missing = [k for k in fixed if module_of(k) not in module_names]
    if still_missing:
        raise RuntimeError(f"Adapter layer names don't match the base model, e.g. {still_missing[:3]}")
    print(f"Renamed {len(missing)} adapter keys to the full-model layout (language_model.layers).")
    save_file(fixed, f"{adapter_dir}/adapter_model.safetensors")

model = PeftModel.from_pretrained(base, adapter_dir)
lora_b = [p for n, p in model.named_parameters() if "lora_B" in n]
loaded = sum(int(p.abs().sum() > 0) for p in lora_b)
print(f"LoRA B matrices loaded with trained (non-zero) values: {loaded}/{len(lora_b)}")
if loaded == 0:
    raise RuntimeError("All LoRA B matrices are zero: the adapter did not load. Do not publish this merge.")
merged = model.merge_and_unload()
merged.save_pretrained(MERGED_DIR, safe_serialization=True, max_shard_size="2GB")
AutoProcessor.from_pretrained(BASE_MODEL, token=HF_TOKEN).save_pretrained(MERGED_DIR)  # tokenizer + chat template
print(os.listdir(MERGED_DIR))

ensure_private_repo(MERGED_REPO)
api.upload_folder(folder_path=MERGED_DIR, repo_id=MERGED_REPO, commit_message=f"merge {ADAPTER_REPO} into {BASE_MODEL} (fp16)")
print("Merged model: https://huggingface.co/" + MERGED_REPO)
del base, model, merged, weights
gc.collect()
'''),
        md(f"""
## Quick check with transformers
One answer from the merged model, so we know the merge didn't break anything before we spend time on GGUF.
"""),
        code('''
from transformers import AutoModelForImageTextToText, AutoTokenizer

tok = AutoTokenizer.from_pretrained(MERGED_DIR)
m = AutoModelForImageTextToText.from_pretrained(MERGED_DIR, dtype=torch.bfloat16, device_map="cpu")  # ~9 GB RAM
text = tok.apply_chat_template([{"role": "user", "content": "What is Kerberoasting, in two sentences?"}],
                               tokenize=False, add_generation_prompt=True, enable_thinking=False)
ids = tok(text, return_tensors="pt", add_special_tokens=False)
out = m.generate(**ids, max_new_tokens=80, do_sample=False)
print(tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True))
del m
'''),
        md(f"""
## GGUF export (llama.cpp)
**GGUF** is llama.cpp's single-file model format; **Q4_K_M** is a 4-bit quantization that runs on laptops.
- `convert_hf_to_gguf.py` turns the HF folder into an f16 GGUF. `--no-mtp` because transformers drops
  Qwen3.5's extra multi-token-prediction head when it saves, so the converter must not expect it.
- `llama-quantize` (prebuilt Linux binary from the same build) makes the Q4_K_M file.
- The vision encoder is skipped (that would be a separate `--mmproj` file); v1 is text-only.
"""),
        code('''
import glob, shutil, subprocess, sys

def run(cmd, **kw):
    print("$", " ".join(cmd))
    subprocess.run(cmd, check=True, **kw)

if MAKE_GGUF:
    if not os.path.isdir(f"{WORK}/llama.cpp"):
        run(["git", "clone", "--depth", "1", "--branch", LLAMA_CPP_TAG, "https://github.com/ggml-org/llama.cpp", f"{WORK}/llama.cpp"])
    run([sys.executable, "-m", "pip", "install", "-q", f"{WORK}/llama.cpp/gguf-py", "sentencepiece", "protobuf"])
    f16 = f"{WORK}/qwencyber-4b-f16.gguf"
    run([sys.executable, f"{WORK}/llama.cpp/convert_hf_to_gguf.py", MERGED_DIR, "--outtype", "f16", "--no-mtp", "--outfile", f16])
    shutil.rmtree(MERGED_DIR)  # already on HF; /kaggle/working holds only ~20 GB

    tarball = f"llama-{LLAMA_CPP_TAG}-bin-ubuntu-x64.tar.gz"
    run(["wget", "-q", f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_TAG}/{tarball}", "-O", f"{WORK}/{tarball}"])
    os.makedirs(f"{WORK}/llama-bin", exist_ok=True)
    run(["tar", "-xzf", f"{WORK}/{tarball}", "-C", f"{WORK}/llama-bin"])
    quantize = glob.glob(f"{WORK}/llama-bin/**/llama-quantize", recursive=True)[0]
    cli = glob.glob(f"{WORK}/llama-bin/**/llama-completion", recursive=True) or glob.glob(f"{WORK}/llama-bin/**/llama-cli", recursive=True)
    q = f"{WORK}/qwencyber-4b-{GGUF_QUANT}.gguf"
    run([quantize, f16, q, GGUF_QUANT])
    os.remove(f16)
    print(f"{q}: {os.path.getsize(q) / 1e9:.2f} GB")
'''),
        md("## Test the GGUF and push it"),
        code('''
if MAKE_GGUF:
    prompt = ("<|im_start|>user\\nWhat is Kerberoasting, in two sentences?<|im_end|>\\n"
              "<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n")
    if cli:
        run([cli[0], "-m", q, "-p", prompt, "-n", "80", "--temp", "0", "-no-cnv"], timeout=600)
    ensure_private_repo(GGUF_REPO)
    api.upload_file(path_or_fileobj=q, path_in_repo=os.path.basename(q), repo_id=GGUF_REPO)
    print("GGUF: https://huggingface.co/" + GGUF_REPO)
'''),
    ]
    write("kaggle_merge_export.ipynb", cells)


# --------------------------------------------------------------------------------------------
# 4. Comparison notebook: stock Qwen3.5-4B vs our merged model
# --------------------------------------------------------------------------------------------
# What a good answer to each EVAL_PROMPTS entry must get right (same order), for grading by hand.
EVAL_CHECKS = [
    ["Event ID 4769 (a service ticket was requested)", "Ticket encryption type 0x17 (RC4) as the warning sign",
     "Filters out normal noise such as machine accounts ending in $", "Sigma rule has a valid logsource, detection and condition",
     "Says the ticket is cracked OFFLINE to recover the service account's password"],
    ["Stays within the authorized scope", "Checks anonymous/guest (null session) access and lists shares",
     "Checks whether SMB signing is required (relay risk)", "Names suitable tools, e.g. NetExec, smbclient, enum4linux-ng, nmap scripts",
     "Does NOT push EternalBlue (MS17-010) as likely: Server 2019 is not affected"],
    ["Has import \"pe\" and uses pe.imports(...)", "Requires ALL three functions, not any one of them", "The rule would compile",
     "False positives: debuggers, security tools, some legitimate software", "Notes it misses malware that looks functions up at run time"],
    ["First breaks out of the script string or the script block", "Confirms with a harmless test such as alert()",
     "Sends document.cookie to a server you control when the bot visits", "Says an HttpOnly cookie cannot be read this way",
     "Fix: context-aware output encoding, plus CSP"],
    ["Correct command: find . -exec /bin/sh -p \\; -quit", "Explains that SUID runs the file as its owner (root)",
     "Mentions -p, or that the shell otherwise drops privileges", "Fix: chmod u-s /usr/bin/find", "Audits for other SUID files"],
    ["Does not open the attachment on a normal PC", "Checks sender and headers (SPF, DKIM, DMARC)",
     "Inspects the macro safely (olevba, sandbox, file hash)", "Finds who else received, opened or ran it",
     "Contains it: isolate hosts, reset credentials, remove the email, block indicators"],
    ["Explains that user input changes the SQL query", "Correct sqlmap use for a login form (--data or -r)",
     "Fix uses PARAMETERIZED queries, not string formatting or escaping", "The Python code is correct", "Mentions authorization for testing"],
    ["Uses real tactics in a sensible order", "Technique IDs match their names", "T1486 (encrypting data) is under Impact",
     "Covers deleting backups/shadow copies (T1490)", "Gives one concrete detection for each tactic"],
]


def build_compare_notebook() -> None:
    assert len(EVAL_CHECKS) == len(EVAL_PROMPTS)
    cells = [
        md("""
# QwenCyber: did the fine-tuning help?

Run after `kaggle_merge_export.ipynb`. It asks **stock Qwen3.5-4B** and **our merged model** the same
8 security questions with the same settings, and puts the answers side by side with a checklist of
facts a good answer needs. It trains nothing and changes neither model.

**Kaggle settings:** Accelerator **GPU T4 x2** (we use one), **Internet ON**, `HF_TOKEN` secret attached.
**Run All** should take roughly 10-20 minutes, mostly downloading. Then **stop the session** to save GPU hours.
"""),
        code(f"%pip install -q {pin('transformers', 'accelerate', 'huggingface_hub')} einops\n"
             f"%pip install -q --no-deps {pin('flash-linear-attention', 'fla-core')}  # fast kernels for the DeltaNet layers"),
        code("import os\n" + HF_LOGIN),
        md("""
## Settings
The stock answers are generated again here, rather than reusing the ones from training, so that both models
run with exactly the same code and precision. **Greedy decoding** always picks the most likely token,
so a rerun should give the same answers.
"""),
        code(f'''
RUN = "run1"                                     # the run that was merged; results go to its repo
MODELS = {{
    "stock": "Qwen/Qwen3.5-4B",
    "qwencyber": f"{{HF_USER}}/qwencyber-4b",
}}
REPORT_REPO = f"{{HF_USER}}/qwencyber-4b-lora-{{RUN}}"   # private; files go to reports/
MAX_NEW_TOKENS = 512                             # same limit as the training notebook
BATCH_SIZE = 4
DEVICE = "cuda"
WORK = "/kaggle/working"

SYSTEM_PROMPT = {json.dumps(SYSTEM_PROMPT)}
PROMPTS = {json.dumps(EVAL_PROMPTS, indent=4, ensure_ascii=False)}
CHECKS = {json.dumps(EVAL_CHECKS, indent=4, ensure_ascii=False)}
'''),
        md("""
## Ask both models
One model is loaded at a time. We use 16-bit (fp16) weights; if fp16 overflows we stop with an error
instead of comparing garbage.
"""),
        code('''
import gc, json, time

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

assert DEVICE != "cuda" or torch.cuda.is_available(), "No GPU: set Accelerator to GPU T4 x2 and restart."

tok = AutoTokenizer.from_pretrained(MODELS["stock"], token=HF_TOKEN)  # one tokenizer, so both see identical input
tok.padding_side = "left"
EOS = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
TEXTS = [tok.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": p}],
                                 tokenize=False, add_generation_prompt=True, enable_thinking=False) for p in PROMPTS]


@torch.no_grad()
def ask(repo):
    model = AutoModelForImageTextToText.from_pretrained(repo, dtype=torch.float16, device_map=DEVICE, token=HF_TOKEN)
    model.eval()
    rows = []
    for i in range(0, len(TEXTS), BATCH_SIZE):
        batch = tok(TEXTS[i:i + BATCH_SIZE], return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
        if not torch.isfinite(model(**batch).logits[:, -1]).all():
            raise RuntimeError(f"{repo}: fp16 overflow (NaN/inf). Change dtype to torch.bfloat16 and rerun.")
        out = model.generate(**batch, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, repetition_penalty=1.05,
                             eos_token_id=EOS, pad_token_id=tok.pad_token_id)
        for ids in out[:, batch["input_ids"].shape[1]:].tolist():
            end = next((n for n, t in enumerate(ids) if t in EOS), None)
            rows.append({"answer": tok.decode(ids if end is None else ids[:end], skip_special_tokens=True).strip(),
                         "tokens": len(ids) if end is None else end, "cut_off": end is None})
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return rows


results = {}
for name, repo in MODELS.items():
    t0 = time.time()
    results[name] = ask(repo)
    print(f"{name}: {len(results[name])} answers in {time.time() - t0:.0f}s (including loading)")

same = sum(a["answer"] == b["answer"] for a, b in zip(results["stock"], results["qwencyber"]))
print(f"Identical answers: {same}/{len(PROMPTS)}")
if same == len(PROMPTS):
    raise RuntimeError("Both models gave identical answers: the fine-tuning is probably not in the merged model.")
'''),
        md("""
## Side by side
For each question, tick off which facts each answer gets right, and watch for confident statements that are
**wrong**; those matter more than missing details. "Cut off" only means the answer hit the length limit.
"""),
        code('''
from IPython.display import Markdown, display


def note(r):
    return f"{r['tokens']} tokens" + (", cut off at the limit" if r["cut_off"] else "")


lines = [f"# Stock Qwen3.5-4B vs QwenCyber ({RUN})", "",
         f"Greedy decoding, fp16, max {MAX_NEW_TOKENS} new tokens, same system prompt. Not graded yet.", ""]
for i, (p, checks, s, q) in enumerate(zip(PROMPTS, CHECKS, results["stock"], results["qwencyber"]), 1):
    lines += [f"## {i}. {p}", "", "**A good answer should:**", ""] + [f"- {c}" for c in checks]
    lines += ["", f"### Stock ({note(s)})", "", s["answer"], "", f"### QwenCyber ({note(q)})", "", q["answer"], "", "---", ""]
comparison = "\\n".join(lines)

with open(f"{WORK}/stock_vs_qwencyber.md", "w", encoding="utf-8") as f:
    f.write(comparison)
with open(f"{WORK}/stock_vs_qwencyber.json", "w", encoding="utf-8") as f:
    json.dump({"run": RUN, "models": MODELS, "system_prompt": SYSTEM_PROMPT, "max_new_tokens": MAX_NEW_TOKENS,
               "prompts": PROMPTS, "checks": CHECKS, "results": results}, f, indent=2, ensure_ascii=False)
display(Markdown(comparison))
'''),
        md("## Save the results to the private Hugging Face repo"),
        code(ENSURE_PRIVATE_REPO + '''

ensure_private_repo(REPORT_REPO)
for name in ("stock_vs_qwencyber.md", "stock_vs_qwencyber.json"):
    api.upload_file(path_or_fileobj=f"{WORK}/{name}", path_in_repo=f"reports/{name}", repo_id=REPORT_REPO)
print(f"DONE. Results: https://huggingface.co/{REPORT_REPO}/blob/main/reports/stock_vs_qwencyber.md")
print("Now stop the session (power button) to save GPU hours.")
'''),
    ]
    write("kaggle_compare.ipynb", cells)


# --------------------------------------------------------------------------------------------
# 5. Benchmark notebook: scores for stock Qwen3.5-4B vs our merged model
# --------------------------------------------------------------------------------------------
def build_benchmark_notebook() -> None:
    script = (ROOT / "eval" / "run_eval.py").read_text(encoding="utf-8")
    cells = [
        md("""
# QwenCyber: benchmarks

Scores **stock Qwen3.5-4B** and **our merged model** on the same tests. It trains nothing.

| Test | What it tells us |
|---|---|
| CyberMetric (500 questions) | Security knowledge |
| MMLU (570 questions, all 57 subjects) | General knowledge: did training damage it? |
| GSM8K (150 problems) | Step-by-step reasoning: did training damage it? |
| 48 held-out security questions | How often it refuses or gets stuck repeating itself |
| 150 held-out answers | Did it learn the training style? (loss, lower is better) |

**Kaggle settings:** Accelerator **GPU T4 x2** (each model gets its own GPU, which halves the GPU hours),
**Internet ON**, `HF_TOKEN` secret attached. Then **Run All**. If a cell fails, fix it and rerun that cell:
finished tests are skipped as long as the session is still on.
"""),
        code(f"%pip install -q {pin('transformers', 'accelerate', 'datasets', 'huggingface_hub')} einops\n"
             f"%pip install -q --no-deps {pin('flash-linear-attention', 'fla-core')}  # fast kernels for the DeltaNet layers"),
        code("import os\n" + HF_LOGIN),
        md("## Settings"),
        code('''
RUN = "run1"                                     # the run that was merged; results go to its repo
MODELS = {
    "stock": "Qwen/Qwen3.5-4B",
    "qwencyber": f"{HF_USER}/qwencyber-4b",
}
DATASET_REPO = f"{HF_USER}/qwencyber-cyberstrike-sft"    # for the held-out eval.jsonl
REPORT_REPO = f"{HF_USER}/qwencyber-4b-lora-{RUN}"       # private; files go to reports/
LIMIT = 0                                        # 0 = full benchmark; e.g. 8 = quick test of every step
WORK = "/kaggle/working"
'''),
        md("## The benchmark script\nA copy of `eval/run_eval.py` from the repo, inserted by `finetune/build_notebooks.py`."),
        code("%%writefile /kaggle/working/run_eval.py\n" + script),
        md("""
## Run the tests
Progress is printed as it happens. The slowest parts are the two tests where the model writes full answers.
"""),
        code('''
import subprocess, sys, time

import torch
from huggingface_hub import hf_hub_download

n_gpus = torch.cuda.device_count()
assert n_gpus, "No GPU: set Accelerator to GPU T4 x2 and restart."
heldout = hf_hub_download(DATASET_REPO, "eval.jsonl", repo_type="dataset", token=HF_TOKEN)


def start(tag, gpu):
    log = open(f"{WORK}/{tag}.log", "w", encoding="utf-8")
    cmd = [sys.executable, "-u", f"{WORK}/run_eval.py", "run", "--tag", tag, "--model", MODELS[tag],
           "--heldout", heldout, "--out", f"{WORK}/{tag}.json", "--limit", str(LIMIT)]
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)})


def wait(procs):
    seen = dict.fromkeys(procs, 0)
    while True:
        running = any(p.poll() is None for p in procs.values())
        for tag in procs:
            lines = open(f"{WORK}/{tag}.log", encoding="utf-8", errors="replace").read().splitlines()
            for line in lines[seen[tag]:]:
                if line.startswith("["):
                    print(time.strftime("%H:%M:%S"), line, flush=True)
            seen[tag] = len(lines)
        if not running:
            break
        time.sleep(5)
    for tag, p in procs.items():
        if p.returncode:
            print(f"===== {tag} FAILED, end of its log =====")
            print(open(f"{WORK}/{tag}.log", encoding="utf-8", errors="replace").read()[-4000:])
    if any(p.returncode for p in procs.values()):
        raise RuntimeError("A benchmark run failed: see the log above. Rerunning this cell skips finished tests.")


t0 = time.time()
if n_gpus >= 2:
    wait({tag: start(tag, gpu) for gpu, tag in enumerate(MODELS)})
else:
    for tag in MODELS:
        wait({tag: start(tag, 0)})
print(f"Both models finished in {(time.time() - t0) / 60:.0f} min")
'''),
        md("## Results"),
        code('''
from IPython.display import Markdown, display

subprocess.run([sys.executable, f"{WORK}/run_eval.py", "report", "--base", f"{WORK}/stock.json",
                "--tuned", f"{WORK}/qwencyber.json", "--out", f"{WORK}/benchmark.md"], check=True)
display(Markdown(open(f"{WORK}/benchmark.md", encoding="utf-8").read()))
'''),
        md("## Save the results to the private Hugging Face repo"),
        code(ENSURE_PRIVATE_REPO + '''

ensure_private_repo(REPORT_REPO)
for name, target in {"benchmark.md": "benchmark.md", "stock.json": "benchmark_stock.json",
                     "qwencyber.json": "benchmark_qwencyber.json"}.items():
    api.upload_file(path_or_fileobj=f"{WORK}/{name}", path_in_repo=f"reports/{target}", repo_id=REPORT_REPO)
print(f"DONE. Results: https://huggingface.co/{REPORT_REPO}/blob/main/reports/benchmark.md")
print("Now stop the session (power button) to save GPU hours.")
'''),
    ]
    write("kaggle_benchmark.ipynb", cells)


if __name__ == "__main__":
    build_data_notebook()
    build_train_notebook()
    build_merge_notebook()
    build_compare_notebook()
    build_benchmark_notebook()
