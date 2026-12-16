"""Qwen3, lightweight LoRA adapters, scalar heads, and checkpoint I/O."""

from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

MODEL_ID = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


class LoRALinear(nn.Module):
    """A frozen projection plus a trainable low rank correction."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: int = 16):
        super().__init__()
        self.base = base
        self.down = nn.Linear(
            base.in_features, rank, bias=False, device=base.weight.device
        )
        self.up = nn.Linear(
            rank, base.out_features, bias=False, device=base.weight.device
        )
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank
        self.enabled = True

    def forward(self, inputs):
        base_output = self.base(inputs)
        if not self.enabled:
            return base_output
        delta = self.up(self.down(inputs.float())) * self.scale
        return base_output + delta.to(base_output.dtype)


def load_tokenizer():
    return AutoTokenizer.from_pretrained(
        MODEL_ID, revision=REVISION, trust_remote_code=False
    )


def load_backbone(device: torch.device):
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        dtype=dtype,
        attn_implementation="sdpa",
        trust_remote_code=False,
    ).to(device)
    if model.config.model_type != "qwen3":
        raise ValueError("This project expects the Qwen3 decoder architecture.")
    model.requires_grad_(False)
    for layer in model.model.layers:
        for name in ("q_proj", "v_proj"):
            setattr(layer.self_attn, name, LoRALinear(getattr(layer.self_attn, name)))
    # Qwen3 has zero attention dropout. Keep scoring and sampling in the same mode.
    return model.eval()


@contextmanager
def reference_policy(actor):
    """Use the unchanged starting policy by disabling the trainable corrections."""
    adapters = [module for module in actor.modules() if isinstance(module, LoRALinear)]
    previous = [module.enabled for module in adapters]
    try:
        for module in adapters:
            module.enabled = False
        yield
    finally:
        for module, enabled in zip(adapters, previous):
            module.enabled = enabled


def make_scalar_head(backbone):
    head = nn.Linear(backbone.config.hidden_size, 1, device=backbone.device)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    return head


class RewardModel(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.backbone = load_backbone(device)
        self.score = make_scalar_head(self.backbone)

    def forward(self, tokens):
        # One unpadded sequence. Read the hidden state at its final token.
        hidden = self.backbone.model(input_ids=tokens[None, :], use_cache=False)
        return self.score(hidden.last_hidden_state[0, -1].float()).squeeze(-1)


class ActorCritic(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.actor = load_backbone(device)
        self.value = make_scalar_head(self.actor)

    def action_scores(self, tokens, prompt_length, *, include_values=True):
        hidden = self.actor.model(input_ids=tokens[None, :], use_cache=False)
        # Position P-1 predicts answer token P, and the final row predicts beyond the answer.
        states = hidden.last_hidden_state[0, prompt_length - 1 : -1]
        targets = tokens[prompt_length:]
        logits = self.actor.lm_head(states).float()
        logp = F.log_softmax(logits, dim=-1).gather(1, targets[:, None]).squeeze(1)
        values = self.value(states.float()).squeeze(-1) if include_values else None
        return logp, values


def ids_tensor(ids, device):
    return torch.as_tensor(ids, dtype=torch.long, device=device)


@torch.no_grad()
def generate(actor, prompt, max_new_tokens: int, *, sample: bool):
    # Full softmax sampling during PPO. The saved log probabilities use this same
    # distribution, so the PPO ratios do not mix probabilities from different policies.
    settings = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=sample,
        top_k=0 if sample else 50,
        top_p=1.0,
        temperature=1.0,
        eos_token_id=actor.generation_config.eos_token_id,
        pad_token_id=actor.generation_config.pad_token_id,
        use_cache=True,
    )
    return actor.generate(
        input_ids=prompt[None, :],
        attention_mask=torch.ones_like(prompt[None, :]),
        generation_config=settings,
    )[0]


def trainable(module):
    return {
        name: param for name, param in module.named_parameters() if param.requires_grad
    }


def save_checkpoint(module, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    save_file(
        {
            name: value.detach().cpu().contiguous()
            for name, value in trainable(module).items()
        },
        temp,
    )
    temp.replace(path)


@torch.no_grad()
def load_checkpoint(module, path: Path):
    weights = load_file(path)
    params = trainable(module)
    if weights.keys() != params.keys():
        raise ValueError(f"Checkpoint keys do not match the model in {path}")
    for name, param in params.items():
        if weights[name].shape != param.shape:
            raise ValueError(f"Checkpoint shape mismatch for {name} in {path}")
    for name, param in params.items():
        param.copy_(weights[name])
