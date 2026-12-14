"""CPU dry run of the training notebook's logic, with a tiny random Qwen3.5 model.

It downloads only the Qwen3.5-4B config + tokenizer (a few MB, no weights), shrinks the config to a
~20M-parameter model with the same layer types, and then runs the notebook's steps:
LoRA target discovery, response-only masking, TrainingArguments and a few Trainer steps (PEFT path,
no 4-bit because bitsandbytes 4-bit needs a GPU). Use it after changing the notebook code.

    python finetune/check_pipeline_cpu.py [path/to/train.jsonl]
"""

from __future__ import annotations

import collections
import json
import re
import sys
import tempfile
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import (AutoConfig, AutoModelForImageTextToText, AutoTokenizer, DataCollatorForSeq2Seq, Trainer,
                          TrainingArguments)

BASE = "Qwen/Qwen3.5-4B"
EXPECTED = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
            "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"}


def tiny_model():
    config = AutoConfig.from_pretrained(BASE)
    text = config.text_config
    text.num_hidden_layers = 4
    text.layer_types = text.layer_types[:4]  # 3 x linear_attention + 1 x full_attention
    text.hidden_size, text.intermediate_size = 64, 128
    text.num_attention_heads, text.num_key_value_heads, text.head_dim = 2, 1, 32
    text.linear_num_key_heads, text.linear_num_value_heads = 2, 4
    text.linear_key_head_dim = text.linear_value_head_dim = 16
    text.mtp_num_hidden_layers = 0
    vision = config.vision_config
    vision.depth, vision.hidden_size, vision.intermediate_size, vision.num_heads = 1, 32, 64, 2
    vision.out_hidden_size = 64
    torch.manual_seed(0)
    model = AutoModelForImageTextToText.from_config(config, dtype=torch.float32)
    print(f"tiny {type(model).__name__}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params")
    return model


def find_targets(model):
    language, vision = collections.Counter(), collections.Counter()
    for name, module in model.named_modules():
        if type(module).__name__ not in ("Linear", "Linear4bit", "Linear8bitLt"):
            continue
        suffix = name.rsplit(".", 1)[-1]
        if "visual" in name:
            vision[suffix] += 1
        elif re.search(r"(^|\.)layers\.\d+\.", name) and "mtp" not in name:
            language[suffix] += 1
    print("language linear:", dict(language))
    print("vision linear:", dict(vision))
    assert set(language) == EXPECTED, set(language) ^ EXPECTED
    assert not set(language) & set(vision)
    return sorted(language)


def make_tokenize(tok, max_len):
    def tokenize(example):
        messages = example["messages"]
        prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        full = tok.apply_chat_template(messages, tokenize=False, enable_thinking=False)
        assert full.startswith(prompt)
        enc = tok(full, add_special_tokens=False, return_offsets_mapping=True, truncation=True, max_length=max_len)
        labels = [t if end > len(prompt) else -100 for t, (_, end) in zip(enc["input_ids"], enc["offset_mapping"])]
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": labels}
    return tokenize


def load_examples(path: str | None):
    if path:
        return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()[:16]]
    return [{"messages": [
        {"role": "system", "content": "You are a security assistant."},
        {"role": "user", "content": f"Question {i}: what does nmap -sV do?"},
        {"role": "assistant", "content": f"Answer {i}: it probes open ports to identify service versions."},
    ]} for i in range(16)]


def main():
    from datasets import Dataset

    tok = AutoTokenizer.from_pretrained(BASE)
    examples = load_examples(sys.argv[1] if len(sys.argv) > 1 else None)
    tokenize = make_tokenize(tok, 512)
    ds = Dataset.from_list(examples).map(tokenize, remove_columns=["messages"] + (["n_tokens"] if "n_tokens" in examples[0] else []))

    ex = ds[0]
    answer = tok.decode([t for t, l in zip(ex["input_ids"], ex["labels"]) if l != -100])
    masked = tok.decode([t for t, l in zip(ex["input_ids"], ex["labels"]) if l == -100])
    print("MASKED tail:", repr(masked[-60:]))
    print("TRAINED part:", repr(answer[:120]), "...", repr(answer[-30:]))
    assert masked.endswith("<think>\n\n</think>\n\n"), "prompt should end with the empty think block"
    assert answer.endswith("<|im_end|>\n"), "the answer should include the end-of-turn token"
    assert examples[0]["messages"][-1]["content"].strip()[:40] in answer

    model = tiny_model()
    targets = find_targets(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=targets,
                                             bias="none", task_type="CAUSAL_LM"))
    assert not [n for n, _ in model.named_modules() if "visual" in n and "lora_" in n]
    model.print_trainable_parameters()

    with tempfile.TemporaryDirectory() as out:
        args = TrainingArguments(
            output_dir=out, max_steps=4, per_device_train_batch_size=2, per_device_eval_batch_size=2,
            gradient_accumulation_steps=2, learning_rate=2e-4, lr_scheduler_type="cosine", warmup_steps=0.05,
            optim="adamw_torch", fp16=False, bf16=False, logging_steps=1, eval_strategy="steps", eval_steps=2,
            save_strategy="steps", save_steps=2, save_total_limit=2, push_to_hub=False, hub_strategy="checkpoint",
            hub_private_repo=True, train_sampling_strategy="group_by_length", prediction_loss_only=True, remove_unused_columns=False,
            report_to="none", seed=42, data_seed=42, use_cpu=True,
        )
        # the notebook uses optim="adamw_8bit"; check the name is accepted (bitsandbytes needed only at train time)
        TrainingArguments(output_dir=out, optim="adamw_8bit", report_to="none", use_cpu=True)
        trainer = Trainer(model=model, args=args, train_dataset=ds, eval_dataset=ds.select(range(4)),
                          data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100, pad_to_multiple_of=8))
        trainer.train()
        losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
        evals = [h["eval_loss"] for h in trainer.state.log_history if "eval_loss" in h]
        print("train losses:", losses, "eval losses:", evals)
        assert losses and evals and all(map(lambda x: x == x, losses))
        assert (Path(out) / "checkpoint-4" / "trainer_state.json").exists()
        trainer.train(resume_from_checkpoint=str(Path(out) / "checkpoint-2"))  # resume path works
        model.save_pretrained(Path(out) / "adapter")
        saved = json.loads((Path(out) / "adapter" / "adapter_config.json").read_text())
        print("adapter targets:", sorted(saved["target_modules"]))
        check_merge(Path(out) / "adapter")
    print("\nCPU pipeline check PASSED")


def check_merge(adapter_dir: Path):
    """Same steps as kaggle_merge_export.ipynb: key-name check, load adapter, non-zero LoRA B, merge."""
    from peft import PeftModel
    from safetensors.torch import load_file

    base = tiny_model()
    module_names = {name for name, _ in base.named_modules()}
    weights = load_file(adapter_dir / "adapter_model.safetensors")
    missing = [k for k in weights if k.removeprefix("base_model.model.").split(".lora_")[0] not in module_names]
    assert not missing, missing[:3]
    before = base.model.language_model.layers[0].mlp.down_proj.weight.clone()
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    lora_b = [p for n, p in model.named_parameters() if "lora_B" in n]
    loaded = sum(int(p.abs().sum() > 0) for p in lora_b)
    print(f"merge check: {loaded}/{len(lora_b)} LoRA B matrices non-zero")
    assert loaded > 0
    merged = model.merge_and_unload()
    changed = not torch.equal(before, merged.model.language_model.layers[0].mlp.down_proj.weight)
    print("merge check: merged weights differ from base:", changed)
    assert changed and type(merged).__name__ == "Qwen3_5ForConditionalGeneration"


if __name__ == "__main__":
    main()
