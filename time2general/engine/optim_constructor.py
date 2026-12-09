import logging
from typing import List, Optional, Union

import torch
import torch.nn as nn
from mmengine.logging import print_log
from mmengine.optim.optimizer import DefaultOptimWrapperConstructor, OptimWrapper
from mmengine.registry import OPTIM_WRAPPER_CONSTRUCTORS, OPTIM_WRAPPERS, OPTIMIZERS
from mmengine.utils.dl_utils import mmcv_full_available
from mmengine.utils.dl_utils.parrots_wrapper import _BatchNorm, _InstanceNorm
from torch.nn import GroupNorm, LayerNorm


@OPTIM_WRAPPER_CONSTRUCTORS.register_module()
class ParameterWiseOptimWrapperConstructor(DefaultOptimWrapperConstructor):
    """Optimizer constructor filtering frozen parameters and applying substring key multipliers."""

    def add_params(
        self,
        params: List[dict],
        module: nn.Module,
        prefix: str = "",
        is_dcn_module: Optional[Union[int, float]] = None,
    ) -> None:
        custom_keys = self.paramwise_cfg.get("custom_keys", {})
        sorted_keys = sorted(sorted(custom_keys.keys()), key=len, reverse=True)

        bias_lr_mult = self.paramwise_cfg.get("bias_lr_mult", None)
        bias_decay_mult = self.paramwise_cfg.get("bias_decay_mult", None)
        norm_decay_mult = self.paramwise_cfg.get("norm_decay_mult", None)
        dwconv_decay_mult = self.paramwise_cfg.get("dwconv_decay_mult", None)
        flat_decay_mult = self.paramwise_cfg.get("flat_decay_mult", None)
        bypass_duplicate = self.paramwise_cfg.get("bypass_duplicate", False)
        dcn_offset_lr_mult = self.paramwise_cfg.get("dcn_offset_lr_mult", None)

        is_norm = isinstance(module, (_BatchNorm, _InstanceNorm, GroupNorm, LayerNorm))
        is_dwconv = isinstance(module, nn.Conv2d) and module.in_channels == module.groups

        for name, param in module.named_parameters(recurse=False):
            if not param.requires_grad:
                continue
            param_group = {"params": [param]}
            if bypass_duplicate and self._is_in(param_group, params):
                print_log(f"Skipping duplicate parameter {prefix}.{name}", logger="current", level=logging.WARNING)
                continue

            matched_custom = False
            full_name = f"{prefix}.{name}"
            for key in sorted_keys:
                if key in full_name:
                    matched_custom = True
                    lr_mult = custom_keys[key].get("lr_mult", 1.0)
                    param_group["lr"] = self.base_lr * lr_mult
                    if self.base_wd is not None:
                        decay_mult = custom_keys[key].get("decay_mult", 1.0)
                        param_group["weight_decay"] = self.base_wd * decay_mult
                    for k, v in custom_keys[key].items():
                        param_group[k] = v
                    break

            if not matched_custom:
                if name == "bias" and not (is_norm or is_dcn_module) and bias_lr_mult is not None:
                    param_group["lr"] = self.base_lr * bias_lr_mult
                if (
                    "conv_offset" in prefix
                    and is_dcn_module
                    and dcn_offset_lr_mult is not None
                    and isinstance(module, nn.Conv2d)
                ):
                    param_group["lr"] = self.base_lr * dcn_offset_lr_mult

                if self.base_wd is not None:
                    if is_norm and norm_decay_mult is not None:
                        param_group["weight_decay"] = self.base_wd * norm_decay_mult
                    elif name == "bias" and not is_dcn_module and bias_decay_mult is not None:
                        param_group["weight_decay"] = self.base_wd * bias_decay_mult
                    elif is_dwconv and dwconv_decay_mult is not None:
                        param_group["weight_decay"] = self.base_wd * dwconv_decay_mult
                    elif param.ndim == 1 and not is_dcn_module and flat_decay_mult is not None:
                        param_group["weight_decay"] = self.base_wd * flat_decay_mult

            params.append(param_group)

        if mmcv_full_available():
            from mmcv.ops import DeformConv2d, ModulatedDeformConv2d

            child_is_dcn = isinstance(module, (DeformConv2d, ModulatedDeformConv2d))
        else:
            child_is_dcn = False

        for child_name, child_mod in module.named_children():
            child_prefix = f"{prefix}.{child_name}" if prefix else child_name
            self.add_params(params, child_mod, prefix=child_prefix, is_dcn_module=child_is_dcn)

    def __call__(self, model: nn.Module) -> OptimWrapper:
        model.train()
        if hasattr(model, "module"):
            model = model.module

        wrapper_cfg = self.optim_wrapper_cfg.copy()
        wrapper_cfg.setdefault("type", "OptimWrapper")
        opt_cfg = self.optimizer_cfg.copy()

        if not self.paramwise_cfg:
            opt_cfg["params"] = [p for p in model.parameters() if p.requires_grad]
        else:
            params: List[dict] = []
            self.add_params(params, model)
            opt_cfg["params"] = params

        optimizer = OPTIMIZERS.build(opt_cfg)
        return OPTIM_WRAPPERS.build(wrapper_cfg, default_args=dict(optimizer=optimizer))
