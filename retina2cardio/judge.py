"""Local, frozen finding judge used only by the optional S5 objective."""

from pathlib import Path
import torch

from .evidence import decode


class FrozenJudge:
    def __init__(self, cfg):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        checkpoint = Path(cfg["checkpoint"])
        if not checkpoint.is_dir():
            raise ValueError("S5 needs a local judge checkpoint")
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                checkpoint,
                local_files_only=True,
                dtype=torch.bfloat16,
                device_map=cfg["device_map"],
            )
            .eval()
            .requires_grad_(False)
        )
        self.limit = cfg.get("max_new_tokens", 8192)

    @torch.inference_mode()
    def __call__(self, prompt):
        text = self.tokenizer.apply_chat_template(
            [dict(role="user", content=prompt)], tokenize=False, add_generation_prompt=True
        )
        x = self.tokenizer(text, return_tensors="pt", add_special_tokens=False).to(
            self.model.device
        )
        tokens = self.model.generate(**x, do_sample=False, max_new_tokens=self.limit)[
            0, x.input_ids.size(1) :
        ]
        eos = self.model.generation_config.eos_token_id
        if int(tokens[-1]) not in ([eos] if isinstance(eos, int) else eos):
            raise ValueError("Truncated judge output")
        final = self.tokenizer.decode(tokens, skip_special_tokens=True).rsplit("</think>", 1)[-1]
        return decode(final.strip())
