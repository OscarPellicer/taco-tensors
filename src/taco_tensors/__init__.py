"""Typed samples and plots for TACO collections that declare an ML contract.

``taco`` gives access to the metadata and the files. This package returns the
decoded arrays, using the collection's contract to know what each variable is
(input or target, bands, classes, nodata).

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
