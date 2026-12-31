"""Method-level optimizer steps; callers supply their own reviewed trajectories.

No data construction, dataset readers, folds, test selection, or experiment loops.
"""

import json

from .evidence import bind_action, decode, sha_file, source_key, validate_action, validate_report
from .report_rewards import report_reward
from .segmentation.optimization import advantages, clipped_loss


def _update(parameters, optimizer, losses):
    import torch

    parameters = list(parameters)
    before = [p.detach().cpu().clone() for p in parameters]
    optimizer.zero_grad(set_to_none=True)
    for loss in losses:
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
    if not torch.isfinite(norm) or norm <= 0:
        raise ValueError("Nonfinite or zero gradient")
    optimizer.step()
    changed = sum(not torch.equal(p.detach().cpu(), b) for p, b in zip(parameters, before))
    if not changed:
        raise ValueError("No actual parameter change; do not claim a trained update")
    return dict(changed_parameter_tensors=changed, gradient_norm=float(norm))


def report_sft_step(policy, optimizer, row, episode, weight=1.0):
    """Supervise actual action/return/report turns; segmentation stays frozen."""
    if weight <= 0:
        raise ValueError("Positive weighting required")
    if episode["input_source_key"] != source_key(row) or episode.get(
        "synthetic_fixture", False
    ) != getattr(policy, "synthetic_fixture", False):
        raise ValueError("Real matching teacher episode required")
    if (
        episode.get("report_error")
        or episode.get("invalid_actions")
        or any(t.get("error") or t.get("truncated") for t in episode["turns"])
    ):
        raise ValueError("Invalid or truncated teacher episode")
    validate_report(episode["report"], episode["evidence"])
    turns = episode["turns"]
    if not turns or turns[-1]["stage"] != "report":
        raise ValueError("Complete teacher trajectory required")
    seen = []
    for i, turn in enumerate(turns):
        if turn["stage"] == "draft":
            if i != 0 or not turn["raw"].strip() or turn["state"]["evidence"]:
                raise ValueError("Invalid initial draft")
            continue
        if turns[0]["stage"] == "draft" and turn["state"].get("draft") != turns[0]["raw"]:
            raise ValueError("Unbound draft")
        if turn["state"].get("evidence") != seen:
            raise ValueError("Future/unexecuted teacher evidence")
        response = decode(turn["raw"])
        if turn["stage"] == "plan":
            response = bind_action(response, row)
            validate_action(response, row, seen)
            if response["action"] == "acquire":
                evidence = episode["evidence"][len(seen)]
                if evidence["request"] != response:
                    raise ValueError("Teacher action differs from real request")
                if sha_file(evidence["measurement_receipt"]) != evidence["tool_receipt_sha256"]:
                    raise ValueError("Actual measurement receipt changed")
                from pathlib import Path

                actual = json.loads(Path(evidence["measurement_receipt"]).read_text())
                for key in (
                    "source_sha256",
                    "role",
                    "target",
                    "metric",
                    "value",
                    "mask_sha256",
                    "roi_sha256",
                ):
                    if actual.get(key) != evidence.get(key):
                        raise ValueError("Teacher measurement not grounded")
                for key in ("mask", "roi"):
                    if (
                        evidence.get(key + "_path")
                        and sha_file(evidence[key + "_path"]) != evidence[key + "_sha256"]
                    ):
                        raise ValueError("Actual mask/ROI changed")
                seen.append(evidence)
        elif turn["stage"] != "report" or turn is not turns[-1] or response != episode["report"]:
            raise ValueError("Invalid final supervised report")
    if seen != episode["evidence"]:
        raise ValueError("Unexecuted evidence")
    losses = (
        -policy.logp(t["stage"], row, t["state"], t["raw"]).mean() * weight / len(turns)
        for t in turns
    )
    params = (
        policy.parameters()
        if hasattr(policy, "parameters")
        else (p for p in policy.model.parameters() if p.requires_grad)
    )
    return _update(params, optimizer, losses)


def report_grpo_step(
    policy,
    optimizer,
    row,
    episodes,
    target,
    train_keys,
    *,
    objective,
    reviews=None,
    **weights,
):
    """One on-policy group. Supply frozen judge outputs separately for S5."""
    import torch

    if len(episodes) != 8 or any(not ep["turns"] for ep in episodes):
        raise ValueError("Exactly eight nonempty rollouts required")
    if "reference" not in policy.model.peft_config:
        raise ValueError("Load the SFT checkpoint as both policy and fixed reference")
    if reviews is None:
        reviews = [None] * 8
    if len(reviews) != 8:
        raise ValueError("One review slot per rollout")
    details = [
        report_reward(ep, row, target, train_keys, objective=objective, review=review, **weights)
        for ep, review in zip(episodes, reviews)
    ]
    rewards = [d["total"] for d in details]
    adv = advantages(rewards, [0] * 8)
    if len(set(rewards)) == 1 or not adv.any():
        return dict(
            changed_parameter_tensors=0,
            skipped="constant_reward",
            rewards=rewards,
            reward_details=details,
            objective=objective,
        )
    cached = []
    with torch.no_grad():
        for ep in episodes:
            pairs = []
            for t in ep["turns"]:
                old = (
                    policy.logp(t["stage"], row, t["state"], t["raw"], t["response_ids"])
                    .detach()
                    .cpu()
                )
                policy.model.set_adapter("reference")
                try:
                    ref = (
                        policy.logp(t["stage"], row, t["state"], t["raw"], t["response_ids"])
                        .detach()
                        .cpu()
                    )
                finally:
                    policy.model.set_adapter("default")
                pairs.append((old, ref))
            cached.append(pairs)

    def losses():
        for k, ep in enumerate(episodes):
            for t, (old, ref) in zip(ep["turns"], cached[k]):
                logp = policy.logp(t["stage"], row, t["state"], t["raw"], t["response_ids"])
                loss, _ = clipped_loss(logp, old.to(logp.device), ref.to(logp.device), adv[k])
                yield loss / (8 * len(ep["turns"]))

    result = _update(policy.parameters(), optimizer, losses())
    return dict(
        result,
        rewards=rewards,
        reward_details=details,
        objective=objective,
        segmentation_policy_updated=False,
    )


def segmentation_grpo_step(actor, optimizer, prompt_groups):
    """Update only low-level actor LoRA using independently annotated mask tasks.

    Each supplied group contains inputs, eight sampled response objects and their
    actual target-specific rewards. Constructing those annotations is external.
    """
    rollouts = []
    rewards = []
    groups = []
    for group, batch in enumerate(prompt_groups):
        if len(batch["responses"]) != 8 or len(batch["rewards"]) != 8:
            raise ValueError("Eight response/reward pairs required")
        effective = [
            0.0 if item["truncated"] else reward
            for item, reward in zip(batch["responses"], batch["rewards"])
        ]
        if len(set(effective)) == 1:
            continue
        for item, reward in zip(batch["responses"], batch["rewards"]):
            old, ref = actor.old_and_ref(batch["inputs"], item["ids"])
            rollouts.append((batch["inputs"], item["ids"], old, ref))
            rewards.append(0.0 if item["truncated"] else reward)
            groups.append(group)
    if not rollouts:
        return dict(changed_parameter_tensors=0, skipped="constant_reward")
    adv = advantages(rewards, groups)

    def losses():
        for k, (inputs, ids, old, ref) in enumerate(rollouts):
            current = actor.logp(inputs, ids)
            loss, _ = clipped_loss(current, old.to(current.device), ref.to(current.device), adv[k])
            yield loss / len(rollouts)

    return dict(
        _update(actor.parameters, optimizer, losses()),
        CAD_model_updated=False,
        specialist_updated=False,
    )


def sample_report_group(policy, row, backend, output, tools, max_calls=3):
    """Collect eight independent episodes before any labels or judge reviews are read."""
    from pathlib import Path

    from .evidence import run_episode

    if not policy.sampling:
        raise ValueError("Enable sampling for GRPO")
    return [
        run_episode(
            row,
            policy,
            backend,
            Path(output) / f"rollout_{i}",
            tools=tools,
            max_calls=max_calls,
        )
        for i in range(8)
    ]
