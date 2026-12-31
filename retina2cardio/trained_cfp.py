"""Import the pinned RetSAM adapter used by legacy controller checkpoints."""

from importlib import import_module
from pathlib import Path
import sys

from .evidence import sha_file


def trained_cfp(entry, run, cache):
    if entry["profile"] != "cfp_crop_recheck":
        raise ValueError("Legacy binding only covers CFP vessel policies")
    binding = entry["trained_CFP_implementation"]
    root = Path(binding["package_root"]).resolve()
    package = root / "cad_binary"
    expected = {
        package / "sam_veteran_grpo" / name: run["source_sha256"][name]
        for name in ("specialist_runtime.py", "contract.py", "rewards.py")
    }
    expected[package / "grok_sam/cfp_specialist.py"] = run["mask_tool"]["adapter_source_sha256"]
    expected[package / "grok_sam/core.py"] = binding["utility_source_sha256"]
    for path, h in expected.items():
        if not path.resolve().is_relative_to(root) or sha_file(path) != h:
            raise ValueError("Training-time RetSAM implementation changed")
    sys.path.insert(0, str(root))
    try:
        mod = import_module("cad_binary.sam_veteran_grpo.specialist_runtime")
        if Path(mod.__file__).resolve() != package / "sam_veteran_grpo/specialist_runtime.py":
            raise ValueError("Unexpected specialist module")
        tool = mod.FrozenCFPCropTool(entry["cfp_runtime"], cache)
        for file in expected:
            key = ".".join(file.relative_to(root).with_suffix("").parts)
            if Path(sys.modules[key].__file__).resolve() != file:
                raise ValueError("Unexpected RetSAM dependency")
        return tool
    finally:
        sys.path.remove(str(root))
