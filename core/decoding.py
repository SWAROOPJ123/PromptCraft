"""
Decoding Strategies Module
--------------------------
Implements the four foundational autoregressive text decoding strategies
using Hugging Face's pretrained GPT-2 model.generate() API.

Implemented Strategies:
1. Greedy Search (P=1 argmax at each step; fast, deterministic, prone to loops)
2. Beam Search (breadth-first hypothesis search; optimizes sequence probability)
3. Top-k Sampling (truncates vocabulary to k most probable tokens; stochastic)
4. Nucleus / Top-p Sampling (dynamic cumulative probability mass thresholding; stochastic)

Designed for CSE472 viva defense:
- Detailed algorithmic commentary on each method.
- Transparent parameter passing: pad_token_id, attention_mask, temperature, seeds.
- Clean separation of user prompt and generated continuation text.
- Inference-mode execution (zero gradients, CPU memory protection).
"""

from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any
import time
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
class DecodingConfig:
    """
    Configuration hyperparameter container for text decoding.
    
    Attributes:
        strategy_name: Identifier from config.ALL_STRATEGIES (or strategy)
        strategy: Alias for strategy_name
        max_new_tokens: Number of continuation tokens to synthesize (10-200)
        repetition_penalty: Penalty factor (>1.0 reduces token re-use)
        random_seed: Seed for stochastic sampling reproducibility
        num_beams: Number of active hypotheses for beam search (2-8)
        no_repeat_ngram_size: N-gram repeat blocking in beam search (0=disabled)
        early_stopping: Terminate beam search when all beams produce EOS
        temperature: Logit scaling factor for sampling (higher = more uniform/creative)
        top_k: Vocabulary truncation threshold for Top-k sampling
        top_p: Cumulative probability threshold for Nucleus sampling
    """
    strategy_name: str = ""
    strategy: Optional[str] = None
    max_new_tokens: int = config.DEFAULT_MAX_NEW_TOKENS
    repetition_penalty: float = config.DEFAULTS["repetition_penalty"]
    random_seed: Optional[int] = config.DEFAULTS["random_seed"]

    # Beam Search specific
    num_beams: int = config.DEFAULTS["num_beams"]
    no_repeat_ngram_size: int = config.DEFAULTS["no_repeat_ngram_size"]
    early_stopping: bool = True

    # Stochastic sampling specific
    temperature: float = config.DEFAULTS["temperature"]
    top_k: int = config.DEFAULTS["top_k"]
    top_p: float = config.DEFAULTS["top_p"]

    def __post_init__(self):
        """Ensure strategy and strategy_name aliases are mutually synchronized."""
        if self.strategy is not None and not self.strategy_name:
            self.strategy_name = self.strategy
        elif self.strategy_name and not self.strategy:
            self.strategy = self.strategy_name

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to a dictionary for logging/persistence."""
        return asdict(self)


@dataclass
class GenerationResult:
    """
    Structured outcome of a text generation run.
    """
    strategy: str
    prompt: str
    generated_text: str  # Only continuation without the prompt
    full_text: str       # Combined prompt + continuation
    tokens_generated: int
    generation_time_sec: float
    config_dict: Dict[str, Any]

    @property
    def continuation(self) -> str:
        """Alias for generated_text for consistent API access."""
        return self.generated_text


def _prepare_inputs(
    prompt: str,
    tokenizer: GPT2Tokenizer,
    device: torch.device,
    max_new_tokens: int
) -> Dict[str, torch.Tensor]:
    """
    Encodes the input prompt, validates against GPT-2's 1024 context window,
    truncates if necessary, and constructs input_ids with explicit attention_mask.
    """
    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty or whitespace only.")

    encoded = tokenizer(prompt, return_tensors="pt")
    input_ids = encoded["input_ids"]
    attention_mask = encoded.get("attention_mask", torch.ones_like(input_ids))

    # Context window protection: GPT-2 absolute positional embedding max is 1024
    max_allowable_prompt = config.MAX_CONTEXT_LENGTH - max_new_tokens
    if input_ids.shape[1] > max_allowable_prompt:
        # Truncate prompt from left to preserve the most recent context
        input_ids = input_ids[:, -max_allowable_prompt:]
        attention_mask = attention_mask[:, -max_allowable_prompt:]

    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attention_mask.to(device),
    }


def generate_greedy(
    model: GPT2LMHeadModel,
    tokenizer: GPT2Tokenizer,
    prompt: str,
    cfg: DecodingConfig,
    device: torch.device
) -> GenerationResult:
    """
    Greedy Search Algorithm:
    At each autoregressive time step t, selects the single token w with the maximum
    conditional probability: y_t = argmax_{w in V} P(w | y_<t, x).
    
    Characteristics:
    - Purely deterministic (no temperature, no random sampling).
    - Computationally lightweight (O(1) beam maintenance).
    - Vulnerable to repetitive cycles and myopic locally optimal decisions.
    """
    inputs = _prepare_inputs(prompt, tokenizer, device, cfg.max_new_tokens)
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    prompt_len = input_ids.shape[1]

    # Enforce safe upper bound on tokens to prevent runaway CPU loops
    capped_tokens = min(cfg.max_new_tokens, config.MAX_NEW_TOKENS_CAP)

    start_time = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=capped_tokens,
            do_sample=False,
            num_beams=1,
            repetition_penalty=float(cfg.repetition_penalty),
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    elapsed = time.perf_counter() - start_time

    continuation_ids = output_ids[0, prompt_len:]
    continuation_text = tokenizer.decode(continuation_ids, skip_special_tokens=True)
    full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    return GenerationResult(
        strategy=config.STRATEGY_GREEDY,
        prompt=prompt,
        generated_text=continuation_text,
        full_text=full_text,
        tokens_generated=len(continuation_ids),
        generation_time_sec=elapsed,
        config_dict=cfg.to_dict()
    )


def generate_beam_search(
    model: GPT2LMHeadModel,
    tokenizer: GPT2Tokenizer,
    prompt: str,
    cfg: DecodingConfig,
    device: torch.device
) -> GenerationResult:
    """
    Beam Search Algorithm:
    Maintains a pool of B hypotheses (beam width) at each step. At step t, expands
    all B hypotheses, computes candidate cumulative log probabilities:
    score(y_1:t) = sum_{tau=1}^t log P(y_tau | y_<tau, x), and retains the top B candidates.
    
    Characteristics:
    - Deterministic sequence-level search.
    - Yields higher total sequence log-likelihood than greedy search.
    - Can produce overly generic or repetitious output; mitigated by no_repeat_ngram_size.
    - Temperature and top-k/p are disabled.
    """
    inputs = _prepare_inputs(prompt, tokenizer, device, cfg.max_new_tokens)
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    prompt_len = input_ids.shape[1]

    capped_tokens = min(cfg.max_new_tokens, config.MAX_NEW_TOKENS_CAP)
    num_beams = max(1, int(cfg.num_beams))
    no_repeat = max(0, int(cfg.no_repeat_ngram_size))

    start_time = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=capped_tokens,
            do_sample=False,
            num_beams=num_beams,
            early_stopping=bool(cfg.early_stopping),
            no_repeat_ngram_size=no_repeat,
            repetition_penalty=float(cfg.repetition_penalty),
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    elapsed = time.perf_counter() - start_time

    continuation_ids = output_ids[0, prompt_len:]
    continuation_text = tokenizer.decode(continuation_ids, skip_special_tokens=True)
    full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    return GenerationResult(
        strategy=config.STRATEGY_BEAM,
        prompt=prompt,
        generated_text=continuation_text,
        full_text=full_text,
        tokens_generated=len(continuation_ids),
        generation_time_sec=elapsed,
        config_dict=cfg.to_dict()
    )


def generate_top_k(
    model: GPT2LMHeadModel,
    tokenizer: GPT2Tokenizer,
    prompt: str,
    cfg: DecodingConfig,
    device: torch.device
) -> GenerationResult:
    """
    Top-k Sampling Algorithm (Fan et al., 2018):
    Sorts vocabulary by probability, truncates to the top-k candidate tokens,
    renormalizes the softmax distribution over those k tokens, and samples:
    P'(w) = softmax(z_w / T) for w in V^(k).
    
    Characteristics:
    - Eliminates the long tail of low-probability, nonsensical tokens.
    - Sensitive to distribution sharpness: static k cannot expand during high entropy
      or contract during high certainty.
    - Controlled by temperature T and random seed.
    """
    if cfg.random_seed is not None:
        torch.manual_seed(int(cfg.random_seed))

    inputs = _prepare_inputs(prompt, tokenizer, device, cfg.max_new_tokens)
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    prompt_len = input_ids.shape[1]

    capped_tokens = min(cfg.max_new_tokens, config.MAX_NEW_TOKENS_CAP)
    k = max(1, int(cfg.top_k))

    start_time = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=capped_tokens,
            do_sample=True,
            top_k=k,
            top_p=1.0,  # Explicitly pure top-k (disable top-p)
            temperature=max(0.01, float(cfg.temperature)),
            repetition_penalty=float(cfg.repetition_penalty),
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    elapsed = time.perf_counter() - start_time

    continuation_ids = output_ids[0, prompt_len:]
    continuation_text = tokenizer.decode(continuation_ids, skip_special_tokens=True)
    full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    return GenerationResult(
        strategy=config.STRATEGY_TOP_K,
        prompt=prompt,
        generated_text=continuation_text,
        full_text=full_text,
        tokens_generated=len(continuation_ids),
        generation_time_sec=elapsed,
        config_dict=cfg.to_dict()
    )


def generate_nucleus(
    model: GPT2LMHeadModel,
    tokenizer: GPT2Tokenizer,
    prompt: str,
    cfg: DecodingConfig,
    device: torch.device
) -> GenerationResult:
    """
    Nucleus (Top-p) Sampling Algorithm (Holtzman et al., 2019):
    Computes cumulative probability mass of tokens in descending order and retains
    the smallest subset V^(p) whose cumulative mass exceeds p:
    sum_{w in V^(p)} P(w | y_<t, x) >= p.
    
    Characteristics:
    - Dynamic candidate pool size: automatically expands when the model is uncertain
      (flat distribution) and contracts to few tokens when confident (steep peak).
    - We explicitly set top_k=0 to deactivate Hugging Face's default top_k=50,
      ensuring pure nucleus thresholding.
    """
    if cfg.random_seed is not None:
        torch.manual_seed(int(cfg.random_seed))

    inputs = _prepare_inputs(prompt, tokenizer, device, cfg.max_new_tokens)
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    prompt_len = input_ids.shape[1]

    capped_tokens = min(cfg.max_new_tokens, config.MAX_NEW_TOKENS_CAP)
    p = max(0.01, min(1.0, float(cfg.top_p)))

    start_time = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=capped_tokens,
            do_sample=True,
            top_p=p,
            top_k=0,  # CRITICAL: Disables Hugging Face default top_k=50 for pure top-p
            temperature=max(0.01, float(cfg.temperature)),
            repetition_penalty=float(cfg.repetition_penalty),
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    elapsed = time.perf_counter() - start_time

    continuation_ids = output_ids[0, prompt_len:]
    continuation_text = tokenizer.decode(continuation_ids, skip_special_tokens=True)
    full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    return GenerationResult(
        strategy=config.STRATEGY_TOP_P,
        prompt=prompt,
        generated_text=continuation_text,
        full_text=full_text,
        tokens_generated=len(continuation_ids),
        generation_time_sec=elapsed,
        config_dict=cfg.to_dict()
    )


def generate_text(
    model: GPT2LMHeadModel,
    tokenizer: GPT2Tokenizer,
    prompt: str,
    cfg: DecodingConfig,
    device: Optional[torch.device] = None
) -> GenerationResult:
    """
    Unified generation dispatcher. Routes the request to the corresponding
    decoding strategy function based on cfg.strategy_name.
    """
    if device is None:
        device = next(model.parameters()).device

    if cfg.strategy_name == config.STRATEGY_GREEDY:
        return generate_greedy(model, tokenizer, prompt, cfg, device)
    elif cfg.strategy_name == config.STRATEGY_BEAM:
        return generate_beam_search(model, tokenizer, prompt, cfg, device)
    elif cfg.strategy_name == config.STRATEGY_TOP_K:
        return generate_top_k(model, tokenizer, prompt, cfg, device)
    elif cfg.strategy_name == config.STRATEGY_TOP_P:
        return generate_nucleus(model, tokenizer, prompt, cfg, device)
    else:
        raise ValueError(
            f"Unsupported decoding strategy: '{cfg.strategy_name}'. "
            f"Must be one of {config.ALL_STRATEGIES}"
        )

