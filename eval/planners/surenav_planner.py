"""SuReNav planner (ours; paper §IV-C + §V).

The SuReNav planner couples a GNN-based **relaxation cost estimator**
(:math:`\\Psi_G`) — implemented as a GraphGPS module trained on human
demonstrations — with a differentiable graph A* search. At inference time
the model emits a per-node relaxation cost; the search selects a region
sequence that minimizes the combined path length and relaxation penalty.

Selected regions are projected to a pixel-level navigation mask and smoothed
across consecutive replans by an EMA hysteresis filter, yielding the
admissible space :math:`\\mathcal{R}_\\mathrm{safe} = \\mathcal{R}_\\mathrm{free} \\cup \\mathcal{R}_\\mathrm{rlx}` (paper §IV-A).

Inference depends on the GraphGPS package being importable; see the
top-level README for the ``--graphgps_path`` CLI flag.
"""

import importlib
import os
import time
import types
from typing import Optional

import numpy as np
import torch

gg_base = importlib.import_module("torch_geometric.graphgym.config")

import graphgps  # noqa: F401
from torch_geometric import seed_everything
from torch_geometric.data import Batch
from torch_geometric.graphgym.checkpoint import MODEL_STATE
from torch_geometric.graphgym.model_builder import create_model
from torch_geometric.graphgym.utils.device import auto_select_device

from _common.labels import HARD_LABELS, INDICES
from eval.maps.mapmanager_disk import MapManager
from eval.maps.mapmanager_memory import MapManagerFromFile
from eval.planners.surenav_traj import MapMeta


def _resolve_checkpoint_file(ckpt_dir: str, epoch: Optional[int] = None) -> str:
    """Return ``<ckpt_dir>/<epoch>.ckpt`` (or the latest epoch if ``epoch`` is None)."""
    if not os.path.isdir(ckpt_dir):
        raise FileNotFoundError(f"Checkpoint dir not found: {ckpt_dir}")
    names = os.listdir(ckpt_dir)
    if epoch is not None:
        chosen = str(epoch)
    elif "best.ckpt" in names:
        chosen = "best"
    else:
        epochs = [int(n.split(".")[0]) for n in names if n.endswith(".ckpt") and n != "best.ckpt"]
        if not epochs:
            raise FileNotFoundError(f"No *.ckpt files in {ckpt_dir}")
        chosen = str(max(epochs))
    path = os.path.join(ckpt_dir, f"{chosen}.ckpt")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return path


def _load_pretrained_weights(
    model: torch.nn.Module,
    pretrained_dir: str,
    *,
    seed: int = 0,
    epoch: Optional[int] = None,
) -> torch.nn.Module:
    """Load weights from ``<pretrained_dir>/<seed>/ckpt/<epoch>.ckpt`` into ``model``."""
    ckpt_file = _resolve_checkpoint_file(
        os.path.join(pretrained_dir, str(seed), "ckpt"), epoch=epoch
    )
    print(f"loading checkpoint: {ckpt_file}")
    ckpt = torch.load(ckpt_file, map_location="cpu")
    pretrained_dict = ckpt[MODEL_STATE]
    if pretrained_dict and not next(iter(pretrained_dict.keys())).startswith("model."):
        pretrained_dict = {f"model.{k}": v for k, v in pretrained_dict.items()}
    model.load_state_dict(pretrained_dict, strict=True)
    return model

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


class SureNavPlanner:
    """GNN-based regional constraint relaxation planner (ours)."""

    def __init__(
        self,
        cfg_path: str,
        sem_map_path: str,
        sp_map_path: str,
        region_lbl_json: Optional[str] = None,
        adjacency_json: Optional[str] = None,
        mpp: float = 0.20,
        z_fixed: float = 0.6,
        crop_margin: int = 800,
        *,
        checkpoint_dir: Optional[str] = None,
        checkpoint_epoch: int = 449,
        load_from_file: bool = False,
        sem_map: Optional[np.ndarray] = None,
        sp_map: Optional[np.ndarray] = None,
        region_lbl: Optional[dict] = None,
        adjacency: Optional[dict] = None,
    ):
        self.cfg_path = cfg_path
        self.sem_map_path = sem_map_path
        self.sp_map_path = sp_map_path
        self.region_lbl_json = region_lbl_json
        self.adjacency_json = adjacency_json
        self.checkpoint_epoch = int(checkpoint_epoch)
        self.checkpoint_dir = checkpoint_dir

        self._load_cfg(cfg_path)
        self.net, self.device, self.train_config = self._init_graphgps_model(
            seed=gg_base.cfg.seed
        )

        if not load_from_file:
            self.map_manager = MapManager(
                sem_map_path=self.sem_map_path,
                sp_map_path=self.sp_map_path,
                region_lbl_json=self.region_lbl_json,
                adjacency_json=self.adjacency_json,
                num_classes=11,
            )
        else:
            self.map_manager = MapManagerFromFile(
                sem_map=sem_map,
                sp_map=sp_map,
                region_lbl=region_lbl,
                adjacency=adjacency,
                num_classes=11,
            )

        H, W = self.map_manager.region_map.shape
        self.map_meta = MapMeta(H=H, W=W, meters_per_px=mpp, z_fixed=z_fixed)
        self.crop_margin = crop_margin

        self.color_path = [(0.4, 1.0, 0.1, 1.0)]
        self.size = [5.0]
        self.visualize = True

        self.min_turn_radius_m = 2.0
        self.step_m = 0.25
        self.n_theta = 72
        self.goal_tol_m = 0.4
        self.heading_tol_rad = np.deg2rad(30)
        self.robot_radius_m = 0.3
        self.iter = 0
        self.start = None
        self.goal = None

        self.ema_alpha_up = 0.80
        self.ema_alpha_down = 0.30
        self.ema_open_th = 0.5
        self.ema_close_th = 0.3
        self._ema_grid = np.zeros((H, W), dtype=np.float32)
        self._open_mask = np.zeros((H, W), dtype=bool)

    def reset(self):
        self.map_manager.reset()
        self.start = None
        self.goal = None
        self.iter = 0
        self._ema_grid = np.zeros_like(self.map_manager.region_map, dtype=np.float32)
        self._open_mask = np.zeros_like(self.map_manager.region_map, dtype=bool)

    def init_sg(self, start, goal):
        self.start = start
        self.goal = goal

    def _load_cfg(self, cfg_path: str):
        """Load the GraphGym YAML and standardize the device."""
        gg = gg_base
        gg.set_cfg(gg.cfg)
        try:
            gg.cfg.set_new_allowed(True)
        except Exception:
            pass

        args_like = types.SimpleNamespace(cfg_file=cfg_path, opts=[])
        gg.load_cfg(gg.cfg, args_like)
        auto_select_device()

        try:
            gg.cfg.set_new_allowed(False)
        except Exception:
            pass

    def _init_graphgps_model(self, *, seed: Optional[int] = None):
        """Build the GraphGPS model and load pretrained weights. Returns (model, device, cfg)."""
        if seed is not None:
            gg_base.cfg.seed = seed
        seed_everything(gg_base.cfg.seed)

        dev_str = str(getattr(gg_base.cfg, "device", "cuda" if torch.cuda.is_available() else "cpu"))
        if dev_str.startswith("cuda") and torch.cuda.is_available():
            if dev_str == "cuda":
                dev_str = "cuda:0"
        else:
            dev_str = "cpu"
        device = torch.device(dev_str)

        model = create_model().to(device)
        if self.checkpoint_dir is not None:
            model = _load_pretrained_weights(
                model, self.checkpoint_dir,
                seed=gg_base.cfg.seed, epoch=self.checkpoint_epoch,
            ).to(device)
        else:
            print("[SureNavPlanner] WARNING: no checkpoint_dir given; running with random weights.")
        return model, device, gg_base.cfg

    def update_and_get_graph(self, observation, center_pos, start_pos, goal_pos):
        return self.map_manager.update_and_build(
            observation, center_pos, start_pos, goal_pos,
            crop_margin_px=self.crop_margin,
        )

    def infer_model(self, graph_data):
        with torch.no_grad():
            self.net.eval()
            pred, _ = self.net(Batch.from_data_list([graph_data]).to(self.device))
            return pred

    def navmap_plan(self, observation, center_pos):
        """Run one replanning step and return ``(nav_map, center_pos)``.

        ``nav_map`` is a float32 grid where 1.0 marks the admissible space
        :math:`\\mathcal{R}_\\mathrm{safe}` and ``inf`` marks blocked cells.
        """
        graph_data, id2local, local2id = self.update_and_get_graph(
            observation, center_pos, self.start, self.goal
        )

        pred = self.infer_model(graph_data)

        path_mask = pred["pred_paths"][0].to("cpu").numpy()
        node_ids = np.where(path_mask > 0.5)[0]
        node_ids = np.array([local2id[i] for i in node_ids if i in local2id])

        sel_mask = np.logical_or(
            np.isin(self.map_manager.region_map, node_ids),
            self.map_manager.sem_map == INDICES["sidewalk"],
        )

        H, W = self.map_manager.region_map.shape
        if self._ema_grid is None or self._ema_grid.shape != (H, W):
            self._ema_grid = np.zeros((H, W), dtype=np.float32)
        if self._open_mask is None or self._open_mask.shape != (H, W):
            self._open_mask = np.zeros((H, W), dtype=bool)

        grid = self._ema_grid
        up, down = float(self.ema_alpha_up), float(self.ema_alpha_down)
        grid[sel_mask] = (1.0 - up) * grid[sel_mask] + up * 1.0
        grid[~sel_mask] = (1.0 - down) * grid[~sel_mask]

        open_th, close_th = float(self.ema_open_th), float(self.ema_close_th)
        self._open_mask[~self._open_mask & (grid >= open_th)] = True
        self._open_mask[self._open_mask & (grid <= close_th)] = False

        hard = np.isin(self.map_manager.sem_map, list(HARD_LABELS))
        self._open_mask[hard] = False
        self._ema_grid[hard] = 0.0

        nav_mask = self._open_mask & (~hard)
        nav_map = np.full_like(self.map_manager.region_map, np.inf, dtype=np.float32)
        nav_map[nav_mask] = 1.0

        self.iter += 1
        return nav_map, center_pos

    def relaxmap_plan(self, observation, center_pos):
        """Return a per-pixel relaxation map for analysis / qualitative figures.

        Each cell takes either the semantic label of the region the model
        relaxed (R_rlx) or ``-1`` for cells outside the relaxed set.
        """
        graph_data, id2local, local2id = self.update_and_get_graph(
            observation, center_pos, self.start, self.goal
        )
        pred = self.infer_model(graph_data)

        path_mask = pred["pred_paths"][0].to("cpu").numpy()
        node_ids = np.where(path_mask > 0.5)[0]
        node_ids = np.array([local2id[i] for i in node_ids if i in local2id])

        relax_mask = np.isin(self.map_manager.region_map, node_ids)
        relax_map = np.full(
            self.map_manager.region_map.shape, -1, dtype=self.map_manager.sem_map.dtype
        )
        relax_map[relax_mask] = self.map_manager.sem_map[relax_mask]
        return relax_map, self.map_manager.region_map
