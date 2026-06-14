from torch_geometric.graphgym.register import register_config
from yacs.config import CfgNode as CN


@register_config('cfg_wandb')
def set_cfg_wandb(cfg):
    """Weights & Biases tracker configuration.

    Disabled by default for the public release. Override in your config or
    on the CLI to re-enable for debugging:
        wandb.use True wandb.entity my-entity wandb.project my-project
    """
    cfg.wandb = CN()
    cfg.wandb.use = False
    cfg.wandb.entity = ""
    cfg.wandb.project = ""
    cfg.wandb.name = ""
