"""Interactive expert-demonstration collection.

The single entry-point :mod:`gather_traj_data` produces both the **static**
(``noaug/``) and the **semi-static** (``aug/``) demonstrations described in
paper §VI-A by drawing a trajectory on a fresh map, then redrawing it on a
perturbed variant of the same map (via
:func:`data_processing.scenario_perturbation.augment_by_path`).
"""
