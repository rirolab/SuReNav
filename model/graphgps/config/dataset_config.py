from torch_geometric.graphgym.register import register_config


@register_config('dataset_cfg')
def dataset_cfg(cfg):
    """Dataset-specific config options."""
    # Where to store the processed `.pt` cache. If empty, defaults to
    # `<dataset.dir>/<dataset_id>/processed`. Set this to a writable path when
    # the raw data lives in a read-only directory.
    cfg.dataset.processed_dir = ""

    # Margin (in pixels) used when cropping the superpixel map around a
    # trajectory during ConstRelax dataset construction.
    cfg.dataset.constrelax_margin_px = 300
