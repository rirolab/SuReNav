"""Semantic-map preprocessing, superpixel segmentation, scenario perturbation.

Pipeline outline:

1. :mod:`superpixel_segmentation` — per-semantic-class fast-SLIC over a labeled map,
   producing the initial region map / region label dict / region adjacency.
2. :mod:`merge_superpixels` — merge superpixels smaller than a threshold into a
   neighbor, deduplicating ID gaps.
3. :mod:`postprocess_maps` — denoising / final cleanups on the labeled map.
4. :mod:`scenario_perturbation` — semi-static augmentation utilities used both
   by data gathering (interactive perturb-and-redraw) and by testing
   (reconstructing semi-static scenarios from job metadata).
"""
