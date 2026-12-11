"""Translate LyCORIS's Diffusers target aliases to this repo's SDXL names."""

import copy
import fnmatch
import logging
import re


logger = logging.getLogger(__name__)

SDXL_TARGET_ALIASES = {
    "conv_in": "input_blocks.0.0",
    "conv_out": "out.2",
    "time_embedding.linear_1": "time_embed.0",
    "time_embedding.linear_2": "time_embed.2",
}
FULL_NO_TIMESTEP_PRESET = "full-no-timestep"
FULL_NO_SHARED_TIMESTEP_PRESET = "full-no-shared-timestep"


def configure_jina_adapter_lycoris_preset(network_module, net_kwargs, adapter, targets=None):
    """Add V3 text-encoder targets while preserving the requested U-Net preset.

    Kohya's text-encoder adapter namespace is retained for inference/export
    compatibility. Explicit names avoid recursively targeting unrelated towers.
    """
    registry = network_module.PRESET
    source = str(net_kwargs.get("preset", "full") or "full")
    preset = copy.deepcopy(registry[source] if source in registry else network_module.read_preset(source))
    if preset is None:
        raise ValueError(f"Unknown LyCORIS preset: {source}")
    fnmatch_mode = bool(preset.get("use_fnmatch", False))
    if targets is None:
        targets = [name if fnmatch_mode else "^" + re.escape(name) + "$"
                   for name, module in adapter.named_modules() if module.__class__.__name__ == "Linear"]
    if not targets:
        raise ValueError("No adapter LoRA target modules were selected")
    preset["text_encoder_target_module"] = []
    preset["text_encoder_target_name"] = list(targets)
    resolved = "_jina_adapter_" + source
    registry[resolved] = preset
    net_kwargs["preset"] = resolved


def _without_timestep_targets(preset, network_class, unet):
    """Expand full's class targets to individual modules before filtering.

    Kohya LyCORIS recursively includes all children of a targeted ResNet, so
    removing time_embed names or adding exclude_name alone cannot remove the
    per-ResNet emb_layers projections. Explicit module paths avoid that recursion.
    """
    classes = set(preset.get(
        "unet_target_module", getattr(network_class, "UNET_TARGET_REPLACE_MODULE", [])
    ) or [])
    patterns = preset.get("unet_target_name", []) or []
    match = fnmatch.fnmatch if preset.get("use_fnmatch", False) else lambda name, pattern: re.match(pattern, name)
    selected = set()
    for name, module in unet.named_modules():
        named_target = any(name == pattern or match(name, pattern) for pattern in patterns)
        if module.__class__.__name__ in classes and not named_target:
            for child_name, child in module.named_modules():
                if getattr(child, "weight", None) is not None:
                    selected.add(name + ("." + child_name if child_name else ""))
        elif named_target and getattr(module, "weight", None) is not None:
            selected.add(name)

    excluded = {name for name in selected if re.search(
        r"(?:^|\.)(?:time_embed|time_embedding|emb_layers|time_emb_proj)(?:\.|$)", name
    )}
    use_fnmatch = bool(preset.get("use_fnmatch", False))
    preset["unet_target_module"] = []
    names = sorted(selected - excluded)
    # A single regex avoids thrashing Python's 512-pattern regex cache while
    # LyCORIS repeatedly checks the ~1000 eligible full-SDXL module paths.
    preset["unet_target_name"] = (
        names if use_fnmatch else ["^(?:" + "|".join(re.escape(name) for name in names) + ")$"]
    ) if names else []
    logger.info("LyCORIS `%s`: excluded %d timestep projection modules: %s",
                FULL_NO_TIMESTEP_PRESET, len(excluded), ", ".join(sorted(excluded)))


def _alias_for_pattern(pattern, use_fnmatch):
    # Limit rewriting to explicit aliases, including their escaped/anchored
    # regex spellings. Preserve user wildcards and unrelated custom patterns.
    for alias in SDXL_TARGET_ALIASES:
        if pattern == alias:
            return alias
        if not use_fnmatch:
            if pattern in {re.escape(alias), "^" + re.escape(alias),
                           re.escape(alias) + "$", "^" + re.escape(alias) + "$"}:
                return alias
    return None


def _without_shared_timestep_targets(preset, unet):
    """Remove only the shared MLP's explicit targets, retaining class coverage.

    In particular, keep the ResnetBlock2D class target so its emb_layers.1
    projections and any per-class algorithm settings behave exactly as full.
    """
    shared_paths = {
        name for name, _ in unet.named_modules()
        if re.search(r"(?:^|\.)(?:time_embed\.(?:0|2)|time_embedding\.linear_[12])$", name)
    }
    shared_patterns = set(shared_paths)
    if not preset.get("use_fnmatch", False):
        for name in shared_paths:
            escaped = re.escape(name)
            shared_patterns.update((escaped, "^" + escaped, escaped + "$", "^" + escaped + "$"))
    patterns = preset.get("unet_target_name", []) or []
    preset["unet_target_name"] = [pattern for pattern in patterns if pattern not in shared_patterns]
    logger.info("LyCORIS `%s`: excluded shared timestep MLP targets; retained ResNet timestep projections",
                FULL_NO_SHARED_TIMESTEP_PRESET)


def configure_sdxl_lycoris_preset(network_module, net_kwargs, unet):
    """Clone the requested preset and resolve only its existing alias targets.

    A full preset gains the previously missed stem/head convolutions and shared
    timestep MLP. An attention-only preset stays attention-only. Actual module
    paths (including wrapper prefixes) are retained in the saved LoRA names.
    """
    network_class = getattr(network_module, "LycorisNetworkKohya", None)
    registry = getattr(network_module, "PRESET", None)
    if network_class is None or not isinstance(registry, dict):
        return

    preset_name = str(net_kwargs.get("preset", "full") or "full")
    if preset_name == "full-no-timesteps":
        preset_name = FULL_NO_TIMESTEP_PRESET
    if preset_name == "full-no-shared-timesteps":
        preset_name = FULL_NO_SHARED_TIMESTEP_PRESET
    no_timestep = preset_name == FULL_NO_TIMESTEP_PRESET
    no_shared_timestep = preset_name == FULL_NO_SHARED_TIMESTEP_PRESET
    source_name = "full" if no_timestep or no_shared_timestep else preset_name
    if source_name in registry:
        preset = copy.deepcopy(registry[source_name])
    elif hasattr(network_module, "read_preset"):
        preset = copy.deepcopy(network_module.read_preset(source_name))
    else:
        return
    if preset is None:
        return  # Leave invalid/custom preset error reporting to LyCORIS.

    use_fnmatch = bool(preset.get("use_fnmatch", False))
    patterns = list(preset.get(
        "unet_target_name", getattr(network_class, "UNET_TARGET_REPLACE_NAME", [])
    ) or [])
    module_names = set(dict(unet.named_modules()))
    replacements = {}
    alias_targets = {}
    translated = []
    for pattern in patterns:
        alias = _alias_for_pattern(pattern, use_fnmatch)
        paths = []
        if alias is not None and alias not in module_names:
            native = SDXL_TARGET_ALIASES[alias]
            paths = sorted(name for name in module_names if name == native or name.endswith("." + native))
        targets = [path if use_fnmatch else re.escape(path) + "$" for path in paths]
        if targets:
            replacements[pattern] = targets
            alias_targets[alias] = targets
        else:
            targets = [pattern]
        for target in targets:
            if target not in translated:
                translated.append(target)
    if not replacements and not no_timestep and not no_shared_timestep:
        return

    preset["unet_target_name"] = translated
    # Preserve per-name algorithm/rank overrides when an alias is translated.
    overrides = preset.get("name_algo_map")
    if isinstance(overrides, dict):
        override_targets = {
            key: alias_targets.get(_alias_for_pattern(key, use_fnmatch), [])
            for key in overrides
        }
        rewritten = {key: value for key, value in overrides.items() if not override_targets[key]}
        for key, value in overrides.items():
            for target in override_targets[key]:
                rewritten.setdefault(target, value)
        preset["name_algo_map"] = rewritten

    if no_timestep:
        _without_timestep_targets(preset, network_class, unet)
    elif no_shared_timestep:
        _without_shared_timestep_targets(preset, unet)

    resolved_name = f"_sdxl_{preset_name}"
    registry[resolved_name] = preset
    net_kwargs["preset"] = resolved_name
    if replacements:
        logger.info("Resolved LyCORIS SDXL targets for preset `%s`: %s", preset_name,
                    ", ".join(f"{old} -> {', '.join(new)}" for old, new in replacements.items()))
