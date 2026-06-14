from torch_geometric.graphgym.register import register_config


@register_config('split')
def set_cfg_split(cfg):
    """Dataset split selection knobs."""
    cfg.dataset.split_mode = 'standard'
    cfg.dataset.split_index = 0
    cfg.dataset.split_dir = './splits'
    cfg.run_multiple_splits = []
