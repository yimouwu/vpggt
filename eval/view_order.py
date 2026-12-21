"""Select a reference view without pretending that a missing pose is known."""

from dataclasses import dataclass


def _indices(n, ids):
    values = tuple(ids)
    if (any(type(i) is not int or not 0 <= i < n for i in values)
            or len(set(values)) != len(values)):
        raise ValueError("Expected distinct zero-based integer view IDs")
    return values


@dataclass(frozen=True)
class ViewOrder:
    """Forward gathers inputs in model order. Inverse restores physical order."""

    forward: tuple
    inverse: tuple

    def remap(self, physical_ids):
        """Return a sorted subset of model IDs for an unordered input mask."""
        ids = _indices(len(self.forward), physical_ids)
        return tuple(sorted(self.inverse[i] for i in ids))


def pose_reference_order(n, known):
    """Move the earliest observed camera to slot zero, preserving other views.

    Gather every per-view tensor along its frame axis using forward. Remap each
    modality's observation IDs separately. Gather predictions using inverse
    before scoring physical pairs. For ordered edges map endpoints individually
    with inverse, since remap sorts IDs. This operation only reorders views.
    It does not change the world coordinate system, establish metric scale
    from a single view, or imply that predictions are invariant to view order.
    """
    if type(n) is not int or n <= 0:
        raise ValueError("Expected a positive integer view count")
    reference = min(_indices(n, known), default=0)
    forward = (reference,) + tuple(i for i in range(n) if i != reference)
    inverse = [0] * n
    for model_id, physical_id in enumerate(forward):
        inverse[physical_id] = model_id
    return ViewOrder(forward, tuple(inverse))
