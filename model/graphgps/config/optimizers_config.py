from torch_geometric.graphgym.register import register_config


@register_config('extended_optim')
def extended_optim_cfg(cfg):
    """Extra optimizer / scheduler knobs on top of GraphGym defaults."""
    cfg.optim.batch_accumulation = 1

    cfg.optim.reduce_factor = 0.1
    cfg.optim.schedule_patience = 10
    cfg.optim.min_lr = 0.0

    cfg.optim.num_warmup_epochs = 50

    cfg.optim.clip_grad_norm = False
    cfg.optim.clip_grad_norm_value = 1.0
