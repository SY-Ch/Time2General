from mmengine.hooks import Hook
from mmengine.runner.checkpoint import _load_checkpoint
from mmseg.registry import HOOKS


def inject_backbone_weights(checkpoint: dict, backbone_weight_path: str) -> None:
    backbone_weights = _load_checkpoint(backbone_weight_path, map_location="cpu")
    if "state_dict" in backbone_weights:
        backbone_weights = backbone_weights["state_dict"]
    prefixed = {
        (k if k.startswith("backbone.") else f"backbone.{k}"): v
        for k, v in backbone_weights.items()
    }
    target = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
    for k, v in prefixed.items():
        target.setdefault(k, v)


@HOOKS.register_module()
class LoadPretrainedBackboneHook(Hook):
    """Populate frozen foundation backbone weights when loading adapter-only checkpoints."""

    def __init__(self, checkpoint_path: str) -> None:
        self.checkpoint_path = checkpoint_path

    def after_load_checkpoint(self, runner, checkpoint: dict) -> None:
        inject_backbone_weights(checkpoint, self.checkpoint_path)
