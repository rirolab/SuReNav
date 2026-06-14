"""Map managers and visualizers used by the testing setup.

Two ``MapManager`` flavors with deliberately different lifecycles:

- :class:`MapManager` (``mapmanager_disk``): loads from file paths,
  exposes ``reset()`` that re-reads from disk. Used by the quantitative
  driver, which runs many trials on the same disk-backed map and resets
  the planner between trials.
- :class:`MapManagerFromFile` (``mapmanager_memory``): accepts pre-loaded
  numpy arrays, makes internal copies, and intentionally **disables**
  ``reset()``. Used by the human-likeness driver, which constructs a
  fresh planner for each job (the map arrays may have been hand-modified
  per job).
"""
