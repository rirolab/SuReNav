"""Utility helpers (config <-> dict, wandb naming)."""

from yacs.config import CfgNode


def cfg_to_dict(cfg_node, key_list=None):
    """Recursively convert a YACS CfgNode to a plain Python dict."""
    key_list = key_list or []
    valid = {tuple, list, str, int, float, bool}
    if not isinstance(cfg_node, CfgNode):
        if type(cfg_node) not in valid:
            return cfg_node
        return cfg_node
    out = {}
    for k, v in dict(cfg_node).items():
        out[k] = cfg_to_dict(v, key_list + [k])
    return out


def make_wandb_name(cfg):
    dataset_name = cfg.dataset.format
    if dataset_name.startswith('PyG-'):
        dataset_name = dataset_name[4:]
    if cfg.dataset.name != 'none':
        dataset_name += f"-{cfg.dataset.name}"
    model_name = cfg.model.type
    if cfg.name_tag:
        model_name += f".{cfg.name_tag}"
    return f"{dataset_name}.{model_name}.r{cfg.run_id}"
