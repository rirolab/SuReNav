"""Schema dispatch for ``augment_by_path`` records.

Both the data-collection driver (``data_gathering/gather_traj_data.py``) and the
``augment_by_path`` helper (``data_processing/scenario_perturbation.py``)
produce two slightly different JSON shapes for the same logical record:

* **Sampling-stage / ``prev_aug_detail``** — saved as a flat list:
  ``[(rid, new_label), ...]`` (``sidewalk_block``) or
  ``[(rid, prev_label, new_label), ...]`` (``constraint_relabel``).
* **Redraw-stage / ``aug_detail``** — saved as a dict wrapping the same items
  under ``{"changed": [...]}``.

Consumers (training loader, human-likeness eval, run_humanlike driver) all
need to walk these records and pull out ``(superpixel_id, new_label)`` pairs.
This module centralizes that dispatch so the variants live in one place.
"""

from typing import Iterator, Tuple

SUPPORTED_AUG_TYPES = frozenset({"sidewalk_block", "constraint_relabel"})


def iter_aug_changes(aug_type, aug_detail) -> Iterator[Tuple[int, int]]:
    """Yield ``(superpixel_id, new_label)`` for each change recorded by ``augment_by_path``.

    ``aug_type=None`` yields nothing. Unknown ``aug_type`` raises ``ValueError``
    before iteration so typos fail fast.

    Item shapes by aug_type:
        ``sidewalk_block``      — ``(rid, new_label)``
        ``constraint_relabel``  — ``(rid, prev_label, new_label)``

    In both cases ``item[0]`` is the rid and ``item[-1]`` is the new label, so
    the same loop handles both.
    """
    if aug_type is None:
        return
    if aug_type not in SUPPORTED_AUG_TYPES:
        raise ValueError(f"Unsupported augmentation type: {aug_type!r}")
    if isinstance(aug_detail, dict):
        changes = aug_detail.get("changed", [])
    else:
        changes = aug_detail or []
    for item in changes:
        yield int(item[0]), int(item[-1])
