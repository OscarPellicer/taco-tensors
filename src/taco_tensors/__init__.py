"""Typed samples and plots for TACO collections that declare a slot contract.

``taco.read`` returns metadata; this returns the arrays a model consumes. The
collection's contract (``tensor:contract``, or ``ml:contract`` in containers
written before that namespace) says what each slot is, and the reader decodes
it accordingly.

    from taco_tensors import Dataset, plot_sample

    ds = Dataset("scenes.zip")
    plot_sample(ds[0])
"""

from .dataset import Dataset, SlotValue
from .viz import plot_sample, plot_slot

__all__ = ["Dataset", "SlotValue", "plot_sample", "plot_slot"]
