"""Build a label-free request from one participant and one eye."""

import argparse
from pathlib import Path

from .evidence import dump, sha_file
from .inputs import validate
from .layered import ROLES


def build_request(root, paths):
    """The caller establishes subject/eye matching before assigning the roles."""
    root = Path(root).resolve()
    if set(paths) not in (set(ROLES), {"CFP"}, set(ROLES[1:])):
        raise ValueError("Provide CFP, three OCTA layers, or all four views")
    views = []
    for role in ROLES:
        if role not in paths:
            continue
        src = (root / paths[role]).resolve()
        views.append(
            dict(
                role=role,
                modality="CFP" if role == "CFP" else "OCTA",
                path=src.relative_to(root).as_posix(),
                sha256=sha_file(src),
            )
        )
    row = dict(id="case", views=views, clinical={}, prompt="<image>", biomarker_evidence=[])
    validate(row)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    p.add_argument("--output", required=True)
    for role in ROLES:
        p.add_argument("--" + role.lower(), dest=role)
    args = p.parse_args()
    paths = {r: getattr(args, r) for r in ROLES if getattr(args, r)}
    dump(args.output, build_request(args.root, paths))


if __name__ == "__main__":
    main()
