"""Translate TOML option spellings into an ArgumentParser's namespace keys."""

import argparse
from typing import Any, Mapping


def normalize_config_aliases(config: Mapping[str, Any], parser: argparse.ArgumentParser) -> dict:
    """Resolve registered long options before argparse supplies destination defaults.

    TOML values already represent parsed values; do not feed them through CLI
    actions (which would, for example, turn ``flag = false`` into true). Keep
    unknown keys for existing downstream validation and legacy config handling.
    Remove alias attributes so later compatibility code cannot override explicit
    CLI values. Conflicting explicit spellings are errors rather than order-
    dependent assignments. Canonical destination names keep their usual meaning.
    """
    destinations = {action.dest for action in parser._actions}
    aliases = {
        option[2:]: (action, option)
        for action in parser._actions
        for option in action.option_strings
        if option.startswith("--") and option[2:] != action.dest
    }
    normalized = {}
    sources = {}
    for key, value in config.items():
        destination = key
        if key not in destinations and key in aliases:
            action, option = aliases[key]
            destination = action.dest
            negative = isinstance(action, argparse._StoreFalseAction) or (
                isinstance(action, argparse.BooleanOptionalAction) and option.startswith("--no-")
            )
            if negative:
                if not isinstance(value, bool):
                    raise ValueError(f"TOML option {key!r} must be a boolean.")
                value = not value
        if destination in normalized and normalized[destination] != value:
            raise ValueError(
                f"Conflicting TOML settings for {destination!r}: {sources[destination]!r} and {key!r}."
            )
        normalized[destination] = value
        sources[destination] = key
    return normalized
