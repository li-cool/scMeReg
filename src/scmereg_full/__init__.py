"""scMeReg-Full: paired RNA and regional methylation integration."""

from importlib import import_module

__all__ = [
    "PreparedDataset",
    "ScMeRegFull",
    "Curriculum",
    "Trainer",
    "load_config",
    "mojito_gcca_anchor",
    "validate_config",
]
__version__ = "1.0.0"

_LAZY_EXPORTS = {
    "load_config": (".config", "load_config"),
    "validate_config": (".config", "validate_config"),
    "PreparedDataset": (".data", "PreparedDataset"),
    "mojito_gcca_anchor": (".data", "mojito_gcca_anchor"),
    "ScMeRegFull": (".model", "ScMeRegFull"),
    "Curriculum": (".training", "Curriculum"),
    "Trainer": (".training", "Trainer"),
}


def __getattr__(name):
    """Load heavy training dependencies only when their public object is used."""

    if name not in _LAZY_EXPORTS:
        raise AttributeError("module {!r} has no attribute {!r}".format(__name__, name))
    module_name, attribute_name = _LAZY_EXPORTS[name]
    value = getattr(import_module(module_name, __name__), attribute_name)
    globals()[name] = value
    return value
