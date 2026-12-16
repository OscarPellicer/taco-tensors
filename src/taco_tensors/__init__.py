"""Typed samples and plots for TACO collections that declare an ML contract.

``taco.read`` returns metadata; this returns the arrays a model consumes. The
collection's contract (``tensor:contract``, or ``ml:contract`` in containers
written before that namespace) says what each variable is, and the reader decodes
it accordingly.

    from taco_tensors import Dataset, plot_sample

    ds = Dataset("scenes.zip")
    plot_sample(ds[0])
"""

from .dataset import Dataset, VariableValue
from .viz import plot_sample, plot_slot, plot_variable  # noqa: F401  (plot_slot: deprecated alias)


def __getattr__(name: str):
    if name == "SlotValue":
        import warnings
        warnings.warn("taco_tensors.SlotValue is deprecated; use VariableValue",
                      DeprecationWarning, stacklevel=2)
        return VariableValue
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["Dataset", "VariableValue", "plot_sample", "plot_variable"]
