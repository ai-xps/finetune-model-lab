"""TRL/PEFT LoRA (and short DPO) on MPS — stack parity and preference contrast.

Avoids Hugging Face ``datasets`` so hosts without Python ``_lzma`` still run.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

from ftlab.train.base import TrainBackend, TrainRequest, TrainResult


def _ensure_lzma_stub() -> None:
    """Some pyenv builds lack ``_lzma``. TRL→datasets imports lzma at import time."""
    import sys
    import types

    try:
        import lzma as _lzma_mod  # noqa: F401

        return
    except ModuleNotFoundError:
        pass
    stub = types.ModuleType("lzma")
    stub.LZMAError = OSError  # type: ignore[attr-defined]

    def _lzma_open(*_a, **_k):  # noqa: ANN001
        raise OSError("lzma unavailable on this Python build")

    stub.open = _lzma_open  # type: ignore[attr-defined]
    sys.modules["lzma"] = stub
    sys.modules["_lzma"] = types.ModuleType("_lzma")


def _hf_dataset(rows: list[dict[str, str]]):
    _ensure_lzma_stub()
    from datasets import Dataset

    return Dataset.from_list(rows)


class TrlBackend(TrainBackend):
    name = "trl"

    def train(self, request: TrainRequest) -> TrainResult:
        smoke = bool(request.extra.get("smoke", False))
        mode = request.extra.get("mode", "sft")  # sft | dpo
        _ensure_lzma_stub()
        try:
            import torch
            from peft import LoraConfig
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:
            return TrainResult(
                run_id=request.run_id,
                adapter_path=request.adapter_path,
                backend=self.name,
                device="n/a",
                peak_memory_gb=None,
                checkpoints=[],
                metrics={},
                status="refused",
                detail=f"trl stack not installed ({e}); pip install -e '.[trl]'",
            )

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        request.adapter_path.mkdir(parents=True, exist_ok=True)

        train_path = request.data_dir / "train.jsonl"
        rows = []
        with train_path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        if smoke:
            rows = rows[: min(32, len(rows))]

        iters = min(request.iters, 20) if smoke else request.iters
        t0 = time.time()

        tokenizer = AutoTokenizer.from_pretrained(request.model_id, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            request.model_id,
            torch_dtype=torch.float16 if device == "mps" else torch.float32,
            trust_remote_code=True,
        )
        model.to(device)

        peft_config = LoraConfig(
            r=request.rank,
            lora_alpha=int(request.extra.get("lora_alpha", 16)),
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        )

        if mode == "dpo":
            return self._train_dpo(
                request=request,
                model=model,
                tokenizer=tokenizer,
                peft_config=peft_config,
                device=device,
                smoke=smoke,
                t0=t0,
            )

        from trl import SFTConfig, SFTTrainer

        def to_text(ex: dict) -> dict:
            msgs = [
                {"role": "system", "content": ex.get("system_prompt", "")},
                {
                    "role": "user",
                    "content": (
                        f"Passage ({ex.get('passage_id', '')}):\n{ex.get('passage', '')}\n\n"
                        f"Question: {ex['question']}"
                        if ex.get("passage")
                        else f"Question: {ex['question']}"
                    ),
                },
                {
                    "role": "assistant",
                    "content": f"{ex['action']}|{ex.get('citation', '')}|{ex.get('answer', '')}",
                },
            ]
            text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False
            )
            return {"text": text}

        ds = _hf_dataset([to_text(r) for r in rows])
        args = SFTConfig(
            output_dir=str(request.adapter_path),
            max_steps=iters,
            per_device_train_batch_size=request.batch_size,
            learning_rate=request.learning_rate,
            logging_steps=5,
            save_steps=max(iters, 1),
            seed=request.seed,
            max_length=request.max_seq_length,
            report_to=[],
            dataset_text_field="text",
        )
        try:
            trainer = SFTTrainer(
                model=model,
                args=args,
                train_dataset=ds,
                peft_config=peft_config,
                processing_class=tokenizer,
            )
            trainer.train()
            trainer.save_model(str(request.adapter_path))
        except Exception as e:  # noqa: BLE001 — surface in experiment log
            return TrainResult(
                run_id=request.run_id,
                adapter_path=request.adapter_path,
                backend=self.name,
                device=device,
                peak_memory_gb=None,
                checkpoints=[],
                metrics={},
                status="refused",
                detail=f"trl sft failed: {e}",
            )
        elapsed = time.time() - t0
        meta = {
            "elapsed_sec": elapsed,
            "mode": "sft",
            "smoke": smoke,
            "device": device,
            "rank": request.rank,
            "platform": platform.system(),
        }
        (request.adapter_path / "ftlab_result.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        return TrainResult(
            run_id=request.run_id,
            adapter_path=request.adapter_path,
            backend=self.name,
            device=device,
            peak_memory_gb=None,
            checkpoints=[request.adapter_path],
            metrics=meta,
            status="smoke" if smoke else "completed",
            detail="trl sft finished",
        )

    def _train_dpo(
        self,
        *,
        request: TrainRequest,
        model,
        tokenizer,
        peft_config,
        device: str,
        smoke: bool,
        t0: float,
    ) -> TrainResult:
        from trl import DPOConfig, DPOTrainer

        prefs_path = request.data_dir / "prefs_train.jsonl"
        rows = []
        with prefs_path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        if smoke:
            rows = rows[: min(16, len(rows))]
        iters = min(
            int(request.extra.get("dpo_iters", request.iters)),
            20 if smoke else request.iters,
        )

        ds = _hf_dataset(
            [
                {
                    "prompt": r["prompt"],
                    "chosen": r["chosen"],
                    "rejected": r["rejected"],
                }
                for r in rows
            ]
        )
        args = DPOConfig(
            output_dir=str(request.adapter_path),
            max_steps=iters,
            per_device_train_batch_size=1,
            learning_rate=request.learning_rate,
            logging_steps=5,
            seed=request.seed,
            report_to=[],
            beta=float(request.extra.get("beta", 0.1)),
            max_length=request.max_seq_length,
        )
        try:
            trainer = DPOTrainer(
                model=model,
                args=args,
                train_dataset=ds,
                processing_class=tokenizer,
                peft_config=peft_config,
            )
            trainer.train()
            trainer.save_model(str(request.adapter_path))
        except Exception as e:  # noqa: BLE001
            return TrainResult(
                run_id=request.run_id,
                adapter_path=request.adapter_path,
                backend=self.name,
                device=device,
                peak_memory_gb=None,
                checkpoints=[],
                metrics={},
                status="refused",
                detail=f"trl dpo failed: {e}",
            )
        elapsed = time.time() - t0
        meta = {
            "elapsed_sec": elapsed,
            "mode": "dpo",
            "smoke": smoke,
            "device": device,
            "beta": request.extra.get("beta", 0.1),
        }
        (request.adapter_path / "ftlab_result.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        return TrainResult(
            run_id=request.run_id,
            adapter_path=request.adapter_path,
            backend=self.name,
            device=device,
            peak_memory_gb=None,
            checkpoints=[request.adapter_path],
            metrics=meta,
            status="smoke" if smoke else "completed",
            detail="trl dpo finished",
        )


_ = Path
