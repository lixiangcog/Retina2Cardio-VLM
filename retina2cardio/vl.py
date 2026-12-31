"""Qwen3-VL decoder with ordered, externally encoded retinal patch tokens."""

import json
from pathlib import Path
from .preprocess import correct

import torch
from PIL import Image
from torch import nn
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

from .alignment import load_backbone, patch_tokens
from .evidence import policy_prompt, sha_file
from .inputs import validate

PREPROCESS = Compose(
    [
        Resize((224, 224)),
        ToTensor(),
        Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ]
)


class RetinalBridge(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.cfp = nn.Linear(width, hidden)
        self.octa = nn.Linear(width, hidden)

    def forward(self, views):
        return [
            (role, (self.cfp if role == "CFP" else self.octa)(tokens)) for role, tokens in views
        ]


def encode_views(row, root, cfp, octa, settings=None):
    validate(row)
    root = Path(root).resolve()
    views = []
    for view in row["views"]:
        src = (root / view["path"]).resolve()
        if not src.is_relative_to(root) or sha_file(src) != view["sha256"]:
            raise ValueError("Image source mismatch")
        encoder = cfp if view["role"] == "CFP" else octa
        with Image.open(src) as image:
            if settings:
                image = correct(image, view["role"], settings)
            pixels = PREPROCESS(image.convert("RGB")).unsqueeze(0)
        tokens = patch_tokens(encoder, pixels.to(next(encoder.parameters())))
        views.append((view["role"], tokens))
    return views


class VLPolicy:
    """Initialize for SFT, or resume from a matched adapter and both projectors."""

    def __init__(
        self,
        base,
        cfp,
        octa,
        root,
        *,
        adapter=None,
        nf4=False,
        train=False,
        sampling=False,
    ):
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import (
            AutoTokenizer,
            BitsAndBytesConfig,
            Qwen3VLForConditionalGeneration,
        )

        if adapter and (Path(adapter) / "SYNTHETIC").exists() != getattr(
            self, "synthetic_fixture", False
        ):
            raise ValueError("Synthetic checkpoints are restricted to the test harness")
        self.preprocessing = None
        if adapter and (Path(adapter) / "preprocessing.json").is_file():
            self.preprocessing = json.loads((Path(adapter) / "preprocessing.json").read_text())
        self.root = root
        self.nf4 = nf4
        self.sampling = sampling
        if adapter is None and not train:
            raise ValueError("Inference requires a trained adapter and retinal projectors")
        if adapter and not (Path(adapter) / "retinal_bridge.pt").is_file():
            raise ValueError("Expected retinal_bridge.pt and a Qwen3-VL adapter")
        self.tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
        kwargs = dict(
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": 0},
        )
        if nf4:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        model = Qwen3VLForConditionalGeneration.from_pretrained(base, **kwargs)
        model.requires_grad_(False)
        self.cfp, self.octa = [
            load_backbone(path, aligned=aligned)
            .to("cuda", torch.bfloat16)
            .eval()
            .requires_grad_(False)
            for path, aligned in [(cfp, False), (octa, True)]
        ]
        self.bridge = RetinalBridge(1024, model.config.text_config.hidden_size).cuda()
        if adapter:
            path = Path(adapter) / "retinal_bridge.pt"
            self.bridge.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            self.model = PeftModel.from_pretrained(model, adapter, is_trainable=train)
            if train:
                self.model.load_adapter(adapter, adapter_name="reference", is_trainable=False)
                self.model.set_adapter("default")
            self.bridge.requires_grad_(False)
        else:
            cfg = LoraConfig(
                r=16,
                lora_alpha=32,
                lora_dropout=0.0,
                bias="none",
                target_modules=r".*language_model\.layers\.\d+\.self_attn\.[qkvo]_proj",
            )
            self.model = get_peft_model(model, cfg)
        if train:
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        self.model.eval()
        self.device = model.get_input_embeddings().weight.device

    def parameters(self):
        for module in (self.model, self.bridge):
            yield from (p for p in module.parameters() if p.requires_grad)

    def save(self, folder):
        self.model.save_pretrained(folder, selected_adapters=["default"])
        if getattr(self, "synthetic_fixture", False):
            (Path(folder) / "SYNTHETIC").touch()
        (Path(folder) / "preprocessing.json").write_text(json.dumps(self.preprocessing))
        torch.save(self.bridge.state_dict(), Path(folder) / "retinal_bridge.pt")

    def _text(self, s):
        ids = self.tokenizer.encode(s, add_special_tokens=False)
        return self.model.get_input_embeddings()(torch.tensor([ids], device=self.device))

    def _prompt(self, stage, row, state):
        return policy_prompt(stage, row, state)

    def _prefix(self, stage, row, state):
        prompt = self._prompt(stage, row, state)
        system = "Retinal research. " + (
            "Write a concise draft." if stage == "draft" else "Return one JSON object only."
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        rendered = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        left, right = rendered.split("<image>", 1)
        parts = [self._text(left)]
        views = encode_views(row, self.root, self.cfp, self.octa, self.preprocessing)
        for role, tokens in self.bridge([(k, v.float()) for k, v in views]):
            parts.extend([self._text("\n" + role + "\n"), tokens.to(parts[0])])
        parts.append(self._text(right))
        return torch.cat(parts, dim=1)

    def logp(self, stage, row, state, response, response_ids=None):
        self.model.train(torch.is_grad_enabled())
        prefix = self._prefix(stage, row, state)
        if response_ids is None:
            response_ids = self.tokenizer.encode(response + "<|im_end|>", add_special_tokens=False)
        if not response_ids or prefix.size(1) + len(response_ids) > 8192:
            raise ValueError("Empty or overlength response")
        target = torch.tensor([response_ids], device=self.device)
        answer = self.model.get_input_embeddings()(target)
        inputs = torch.cat([prefix, answer[:, :-1]], dim=1)
        # Force a new positional context for each independent episode.
        self.model.get_base_model().model.rope_deltas = None
        out = self.model(
            inputs_embeds=inputs,
            attention_mask=inputs.new_ones(inputs.shape[:2], dtype=torch.long),
            logits_to_keep=target.size(1),
            use_cache=False,
        )
        return out.logits.float().log_softmax(-1).gather(-1, target.unsqueeze(-1)).flatten()

    @torch.no_grad()
    def generate(self, stage, row, state, limit):
        self.model.eval()
        prefix = self._prefix(stage, row, state)
        if prefix.size(1) + limit > 8192:
            raise ValueError("Exceeds context budget")
        args = (
            dict(temperature=1.0, top_p=1.0, top_k=0)
            if self.sampling
            else dict(temperature=None, top_p=None, top_k=None)
        )
        self.model.get_base_model().model.rope_deltas = None
        tokens = self.model.get_base_model().generate(
            inputs_embeds=prefix,
            attention_mask=prefix.new_ones(prefix.shape[:2], dtype=torch.long),
            max_new_tokens=limit,
            use_cache=True,
            do_sample=self.sampling,
            repetition_penalty=1.0,
            **args,
        )[0]
        self.last_response_ids = tokens.tolist()
        eos = self.model.generation_config.eos_token_id
        self.last_response_truncated = tokens[-1].item() not in (
            [eos] if isinstance(eos, int) else eos
        )
        return self.tokenizer.decode(tokens, skip_special_tokens=True)

    def __call__(self, stage, row, state):
        return self.generate(stage, row, state, 700 if stage == "plan" else 1600)
