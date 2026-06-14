from torch_geometric.graphgym.register import register_config
from yacs.config import CfgNode as CN


@register_config('posenc')
def set_cfg_posenc(cfg):
    """
    Positional encoding placeholders.
    """
    cfg.posenc_LapPE = CN()
    cfg.posenc_LapPE.enable = False
    cfg.posenc_LapPE.dim_pe = 0

    cfg.posenc_EquivStableLapPE = CN()
    cfg.posenc_EquivStableLapPE.enable = False
