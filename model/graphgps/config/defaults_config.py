from torch_geometric.graphgym.register import register_config


@register_config('overwrite_defaults')
def overwrite_defaults_cfg(cfg):
    """Override GraphGym defaults that don't fit this project."""
    cfg.train.mode = 'custom'
    cfg.dataset.name = 'none'
    cfg.round = 5


@register_config('extended_cfg')
def extended_cfg(cfg):
    """Extra top-level options not covered by GraphGym."""
    cfg.name_tag = ""
    cfg.train.ckpt_best = False
