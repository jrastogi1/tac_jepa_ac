"""Small standard-library compatibility helpers for Jai's Python 3.8 runtime."""


def remove_prefix(value, prefix):
    return value[len(prefix):] if value.startswith(prefix) else value


def remove_suffix(value, suffix):
    return value[:-len(suffix)] if suffix and value.endswith(suffix) else value
