"""Output-folder suffix derivation, shared by train.py and evaluate.py.

Examples:
    bald + seed=42                  -> "_bald_seed42"
    bald + augmentation + seed=42   -> "_bald_aug_seed42"
    random + seed=42                -> "_random_seed42"
    dataset=mscmr + random + seed=0 -> "_mscmr_random_seed0"
    dataset=mscmr + experiment=foo + seed=42 -> "_mscmr_foo_seed42"
"""


def is_augmentation_enabled(cfg):
    """Accept either `augmentation: true` or `augmentation: {enabled: true}`."""
    aug_cfg = cfg.get("augmentation", False)
    if isinstance(aug_cfg, dict):
        return bool(aug_cfg.get("enabled", False))
    return bool(aug_cfg)


def run_suffix(mode, experiment, seed, seed_from_cli, dataset_tag, augment=False):
    # `seed_from_cli` stays in the signature for shared caller compatibility;
    # suffixes use the resolved seed regardless of where it came from.
    _ = seed_from_cli
    parts = []
    if dataset_tag:
        parts.append(dataset_tag)
    if experiment:
        parts.append(experiment)
    else:
        parts.append(mode)
    if augment:
        parts.append("aug")
    if seed is not None:
        parts.append(f"seed{seed}")
    return ("_" + "_".join(parts)) if parts else ""
