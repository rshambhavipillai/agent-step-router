"""Load and manage AWQ-quantized models for trajectory replay on Kaggle.

One model at a time on a T4 (16 GB). Mid and mid_high tiers share the 7B model.
Dry-run mode uses MockModelPool (no GPU, estimates tokens from char length).
"""

from __future__ import annotations

import gc
from dataclasses import dataclass

TIER_TO_MODEL: dict[str, str] = {
    "low": "Qwen/Qwen2.5-3B-Instruct-AWQ",
    "mid": "Qwen/Qwen2.5-7B-Instruct-AWQ",
    "mid_high": "Qwen/Qwen2.5-7B-Instruct-AWQ",
    "high": "Qwen/Qwen2.5-14B-Instruct-AWQ",
}


@dataclass
class GenerateResult:
    """Token counts and generated text from one model call."""

    prompt_tokens: int
    completion_tokens: int
    text: str
    tool_calls: list[dict] | None = None


class ModelPool:
    """Manage one-at-a-time loading of AWQ models on a single GPU."""

    def __init__(self, tier_to_model: dict[str, str] | None = None) -> None:
        self._tier_to_model = tier_to_model or dict(TIER_TO_MODEL)
        self._loaded_model_id: str | None = None
        self._model = None
        self._tokenizer = None

    @property
    def loaded_model_id(self) -> str | None:
        return self._loaded_model_id

    def model_id_for_tier(self, tier: str) -> str:
        if tier not in self._tier_to_model:
            raise ValueError(f"Unknown tier {tier!r}")
        return self._tier_to_model[tier]

    def ensure_loaded(self, tier: str) -> None:
        """Load the model for *tier*, unloading the current one if different."""
        model_id = self.model_id_for_tier(tier)
        if model_id == self._loaded_model_id:
            return
        self._unload()
        self._load(model_id)

    def generate(
        self,
        messages: list[dict],
        functions: list[dict] | None = None,
        *,
        max_new_tokens: int = 512,
    ) -> GenerateResult:
        """Apply chat template, generate, return token counts."""
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("No model loaded — call ensure_loaded first")

        import torch

        tools = functions if functions else None
        input_ids = self._tokenizer.apply_chat_template(
            messages,
            tools=tools,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(self._model.device)

        prompt_tokens = input_ids.shape[1]

        with torch.no_grad():
            output_ids = self._model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        new_ids = output_ids[0, prompt_tokens:]
        completion_tokens = len(new_ids)
        text = self._tokenizer.decode(new_ids, skip_special_tokens=True)

        return GenerateResult(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            text=text,
        )

    def count_tokens(
        self,
        messages: list[dict],
        functions: list[dict] | None = None,
    ) -> int:
        """Count prompt tokens without generating."""
        if self._tokenizer is None:
            raise RuntimeError("No model loaded — call ensure_loaded first")
        tools = functions if functions else None
        input_ids = self._tokenizer.apply_chat_template(
            messages,
            tools=tools,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        return input_ids.shape[1]

    def _load(self, model_id: str) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(model_id)
        self._model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map="auto",
        )
        self._loaded_model_id = model_id

    def _unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None
        self._loaded_model_id = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


class MockModelPool(ModelPool):
    """Drop-in replacement for local testing without a GPU.

    Estimates token counts from message character lengths (chars // 4),
    matching the approximation used in weeks 1–3.
    """

    def __init__(self, tier_to_model: dict[str, str] | None = None) -> None:
        super().__init__(tier_to_model)

    def ensure_loaded(self, tier: str) -> None:
        self._loaded_model_id = self.model_id_for_tier(tier)

    def generate(
        self,
        messages: list[dict],
        functions: list[dict] | None = None,
        *,
        max_new_tokens: int = 512,
    ) -> GenerateResult:
        if self._loaded_model_id is None:
            raise RuntimeError("No model loaded — call ensure_loaded first")
        prompt_tokens = _estimate_tokens(messages, functions)
        completion_tokens = max_new_tokens // 4
        return GenerateResult(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            text="[mock response]",
        )

    def count_tokens(
        self,
        messages: list[dict],
        functions: list[dict] | None = None,
    ) -> int:
        return _estimate_tokens(messages, functions)

    def _load(self, model_id: str) -> None:
        self._loaded_model_id = model_id

    def _unload(self) -> None:
        self._loaded_model_id = None


def _estimate_tokens(
    messages: list[dict],
    functions: list[dict] | None = None,
) -> int:
    char_count = len(str(messages))
    if functions:
        char_count += len(str(functions))
    return max(char_count // 4, 1)
