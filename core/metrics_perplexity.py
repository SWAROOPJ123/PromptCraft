"""
Perplexity Calculation Module
------------------------------
Computes the autoregressive conditional perplexity (PPL) of the generated
continuation text given the prompt, using the exact pretrained GPT-2 model.

Mathematical Formulation:
Given prompt tokens x = (x_1, ..., x_M) and continuation tokens y = (y_1, ..., y_N):
Loss = - 1/N * sum_{i=1}^N log P_theta(y_i | x, y_<i)
Perplexity = exp(Loss)

Prompt tokens x are masked out with target label -100 so that only the
synthesized continuation tokens contribute to the CrossEntropy loss.

Crucial Viva Defense & NLP Theory Notes:
1. Model Confidence != Text Quality:
   Perplexity measures how surprised the language model is by the continuation.
   Low perplexity means high probability under GPT-2, not necessarily factual truth,
   human coherence, or narrative engagement.
2. Self-Evaluation Bias (Scorer == Generator):
   Because the generating model is also used to evaluate perplexity, deterministic
   methods (Greedy and Beam Search) naturally achieve low perplexity because they
   explicitly select high-probability tokens.
3. Degenerate Repetition Loop Paradox:
   Pathological repetitive text (e.g. "the cat the cat the cat") produces
   extremely low perplexity because the language model becomes overwhelmingly
   confident in the repeating tokens. Lower perplexity must never be naively
   presented as "better".
"""

from typing import Optional, Dict, Any
from dataclasses import dataclass, asdict
import math
import sys
from pathlib import Path
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

# Ensure promptcraft root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import config


@dataclass
class PerplexityResult:
    """
    Structured outcome of conditional perplexity evaluation.
    """
    perplexity: float
    loss: float
    evaluated_tokens: int
    is_valid: bool
    note: str

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary for logging and storage."""
        return asdict(self)


def compute_conditional_perplexity(
    model: GPT2LMHeadModel,
    tokenizer: GPT2Tokenizer,
    prompt: str,
    continuation: str,
    device: Optional[torch.device] = None
) -> PerplexityResult:
    """
    Computes conditional perplexity of continuation tokens conditioned on the prompt.

    Args:
        model: Pretrained GPT-2 model in eval mode.
        tokenizer: Pretrained GPT-2 tokenizer.
        prompt: Initial conditioning prompt text.
        continuation: Generated continuation text to score.
        device: Target execution device (defaults to model device).

    Returns:
        PerplexityResult dataclass containing PPL, loss, and diagnostic notes.
    """
    if device is None:
        device = next(model.parameters()).device

    if not continuation or not continuation.strip():
        return PerplexityResult(
            perplexity=float("nan"),
            loss=float("nan"),
            evaluated_tokens=0,
            is_valid=False,
            note="Continuation is empty. Perplexity is mathematically undefined."
        )

    # Tokenize full sequence (prompt + continuation) to preserve BPE token boundaries
    full_text = prompt + continuation
    encoded_full = tokenizer(full_text, return_tensors="pt")
    encoded_prompt = tokenizer(prompt, return_tensors="pt")

    input_ids = encoded_full["input_ids"]
    prompt_len = encoded_prompt["input_ids"].shape[1]
    total_len = input_ids.shape[1]

    # Context window guardrail: truncate if exceeding GPT-2 max 1024 tokens
    if total_len > config.MAX_CONTEXT_LENGTH:
        input_ids = input_ids[:, -config.MAX_CONTEXT_LENGTH:]
        # Recalculate prompt_len relative to truncated start
        excess = total_len - config.MAX_CONTEXT_LENGTH
        prompt_len = max(0, prompt_len - excess)
        total_len = config.MAX_CONTEXT_LENGTH

    continuation_token_count = total_len - prompt_len

    if continuation_token_count <= 0:
        return PerplexityResult(
            perplexity=float("nan"),
            loss=float("nan"),
            evaluated_tokens=0,
            is_valid=False,
            note="No continuation tokens found after tokenization."
        )

    # Construct target labels: mask prompt tokens with -100 (ignored in CrossEntropyLoss)
    target_ids = input_ids.clone()
    target_ids[:, :prompt_len] = -100

    input_ids = input_ids.to(device)
    target_ids = target_ids.to(device)

    with torch.inference_mode():
        outputs = model(input_ids=input_ids, labels=target_ids)
        loss = outputs.loss.item()

    # Perplexity is exp(mean NLL loss)
    try:
        ppl = math.exp(loss)
    except OverflowError:
        ppl = float("inf")

    return PerplexityResult(
        perplexity=round(ppl, 2),
        loss=round(loss, 4),
        evaluated_tokens=continuation_token_count,
        is_valid=True,
        note="Perplexity conditioned on prompt (prompt tokens masked from loss)."
    )

