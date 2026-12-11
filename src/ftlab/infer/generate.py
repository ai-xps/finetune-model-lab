"""Generate decision records with MLX or Transformers."""

from __future__ import annotations

from typing import Any

from ftlab.data.schema import Example

# Process-local cache: (model_id, adapter_path) -> (model, tokenizer)
_MLX_CACHE: dict[tuple[str, str | None], tuple[Any, Any]] = {}


def format_user_prompt(ex: Example) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": ex.system_prompt},
        {"role": "user", "content": ex.messages()[1]["content"]},
    ]


def _load_mlx(model_id: str, adapter_path: str | None):
    key = (model_id, adapter_path)
    if key not in _MLX_CACHE:
        from mlx_lm import load

        _MLX_CACHE[key] = load(model_id, adapter_path=adapter_path)
    return _MLX_CACHE[key]


def generate_mlx(
    model_id: str,
    messages: list[dict[str, str]],
    *,
    adapter_path: str | None = None,
    max_tokens: int = 64,
) -> str:
    from mlx_lm import generate

    model, tokenizer = _load_mlx(model_id, adapter_path)
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    try:
        from mlx_lm.sample_utils import make_sampler

        sampler = make_sampler(temp=0.0)
        out = generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=sampler,
            verbose=False,
        )
    except TypeError:
        out = generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            temp=0.0,
            verbose=False,
        )
    return out.strip()


def generate_hf(
    model_id: str,
    messages: list[dict[str, str]],
    *,
    adapter_path: str | None = None,
    max_tokens: int = 64,
    device: str = "mps",
) -> str:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, trust_remote_code=True
    )
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    model.to(device)
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out_ids = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
    gen = tokenizer.decode(
        out_ids[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=True
    )
    return gen.strip()


def predict_split_mlx(
    model_id: str,
    examples: list[Example],
    *,
    adapter_path: str | None = None,
) -> list[str]:
    return [
        generate_mlx(model_id, format_user_prompt(ex), adapter_path=adapter_path)
        for ex in examples
    ]


def demo_pair(ex: Example, base_out: str, tuned_out: str) -> dict[str, Any]:
    return {
        "id": ex.id,
        "category": ex.category,
        "question": ex.question,
        "gold": ex.record(),
        "base": base_out,
        "tuned": tuned_out,
    }
