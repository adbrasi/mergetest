#!/usr/bin/env python
"""Utilities for merging Wan 2.2 LoRAs into checkpoints or new adapters."""

import argparse
import logging
import shutil
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from musubi_tuner.utils import sai_model_spec
from musubi_tuner.utils.device_utils import clean_memory_on_device
from musubi_tuner.utils.lora_utils import filter_lora_state_dict
from musubi_tuner.utils.model_utils import str_to_dtype
from musubi_tuner.utils.safetensors_utils import mem_eff_save_file
from musubi_tuner.wan.configs import WAN_CONFIGS
from musubi_tuner.wan.modules.model import detect_wan_sd_dtype, load_wan_model

logger = logging.getLogger(__name__)


@dataclass
class ModuleSpec:
    in_dim: int
    out_dim: int
    kernel: Tuple[int, int]
    max_rank: int

    @property
    def is_conv(self) -> bool:
        return self.kernel != (0, 0)

    @property
    def is_conv_1x1(self) -> bool:
        return self.kernel == (1, 1)


def _pattern_for(index: int, patterns: Optional[Sequence[Optional[str]]]) -> Optional[str]:
    if not patterns:
        return None
    if index < len(patterns):
        return patterns[index]
    return patterns[-1]


def _ensure_ratios(paths: Sequence[str], ratios: Optional[Sequence[float]]) -> Optional[List[float]]:
    if not paths:
        return None
    if ratios is None:
        return [1.0] * len(paths)
    if len(ratios) != len(paths):
        raise ValueError("Number of ratios must match number of LoRA models.")
    return list(ratios)


def _load_lora_states(
    paths: Sequence[str],
    include_patterns: Optional[Sequence[Optional[str]]] = None,
    exclude_patterns: Optional[Sequence[Optional[str]]] = None,
) -> List[Dict[str, torch.Tensor]]:
    states: List[Dict[str, torch.Tensor]] = []
    for idx, path in enumerate(paths):
        logger.info("Loading LoRA: %s", path)
        weights_sd = load_file(path)
        include = _pattern_for(idx, include_patterns)
        exclude = _pattern_for(idx, exclude_patterns)
        if include or exclude:
            weights_sd = filter_lora_state_dict(weights_sd, include_pattern=include, exclude_pattern=exclude)
        states.append(weights_sd)
    return states


def _update_module_spec(specs: Dict[str, ModuleSpec], module: str, down: torch.Tensor, up: torch.Tensor) -> None:
    kernel = (0, 0)
    if down.ndim == 4:
        kernel = (int(down.shape[2]), int(down.shape[3]))
    spec = specs.get(module)
    if spec is None:
        specs[module] = ModuleSpec(
            in_dim=int(down.shape[1]),
            out_dim=int(up.shape[0]),
            kernel=kernel,
            max_rank=int(down.shape[0]),
        )
        return
    if spec.in_dim != down.shape[1] or spec.out_dim != up.shape[0] or spec.kernel != kernel:
        raise ValueError(f"Module {module} has incompatible shapes across LoRAs.")
    spec.max_rank = max(spec.max_rank, int(down.shape[0]))


def _compute_delta(down: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if down.ndim == 2:
        return up @ down
    if down.shape[2:] == (1, 1):
        up_mat = up.view(up.shape[0], up.shape[1])
        down_mat = down.view(down.shape[0], down.shape[1])
        return (up_mat @ down_mat).view(up.shape[0], down.shape[1], 1, 1)
    conved = F.conv2d(down.permute(1, 0, 2, 3), up)
    return conved.permute(1, 0, 2, 3)


def _merge_loras_to_state_dict(
    lora_states: Sequence[Dict[str, torch.Tensor]],
    ratios: Sequence[float],
    target_rank: Optional[int],
    target_conv_rank: Optional[int],
    clamp_quantile: Optional[float],
    dtype: torch.dtype,
) -> Dict[str, torch.Tensor]:
    module_specs: Dict[str, ModuleSpec] = {}
    deltas: Dict[str, torch.Tensor] = {}

    for state, ratio in zip(lora_states, ratios):
        if ratio == 0:
            continue
        for key in state.keys():
            if not key.endswith(".lora_down.weight"):
                continue
            module = key[: -len(".lora_down.weight")]
            down = state[key].float()
            up_key = module + ".lora_up.weight"
            if up_key not in state:
                raise ValueError(f"Missing lora_up weight for module {module}")
            up = state[up_key].float()
            alpha = state.get(module + ".alpha", torch.tensor(down.shape[0], dtype=torch.float32))
            scale = ratio * (alpha.float().item() / float(down.shape[0]))
            _update_module_spec(module_specs, module, down, up)
            delta = _compute_delta(down, up) * scale
            if module not in deltas:
                deltas[module] = delta
            else:
                deltas[module] = deltas[module] + delta

    merged: Dict[str, torch.Tensor] = {}
    for module, delta in deltas.items():
        spec = module_specs[module]
        if spec.is_conv:
            if spec.is_conv_1x1:
                mat = delta.view(spec.out_dim, spec.in_dim)
                rank_limit = target_rank if target_rank is not None else spec.max_rank
            else:
                mat = delta.view(spec.out_dim, spec.in_dim * spec.kernel[0] * spec.kernel[1])
                rank_limit = target_conv_rank if target_conv_rank is not None else spec.max_rank
        else:
            mat = delta
            rank_limit = target_rank if target_rank is not None else spec.max_rank

        rank_limit = max(1, min(rank_limit, mat.shape[0], mat.shape[1]))
        U, S, Vh = torch.linalg.svd(mat, full_matrices=False)
        non_zero = torch.count_nonzero(S > 1e-8).item()
        rank = min(rank_limit, max(0, int(non_zero)))
        if rank == 0:
            logger.info("Skipping module %s because the merged delta is zero.", module)
            continue
        U = U[:, :rank]
        S = S[:rank]
        Vh = Vh[:rank, :]
        U = U @ torch.diag(S)

        if clamp_quantile is not None:
            flat = torch.cat([U.flatten(), Vh.flatten()])
            hi = torch.quantile(flat, clamp_quantile).item()
            lo = -hi
            U = U.clamp(lo, hi)
            Vh = Vh.clamp(lo, hi)

        if spec.is_conv:
            if spec.is_conv_1x1:
                up_tensor = U.view(spec.out_dim, rank, 1, 1).to(dtype)
                down_tensor = Vh.view(rank, spec.in_dim, 1, 1).to(dtype)
            else:
                up_tensor = U.view(spec.out_dim, rank, 1, 1).to(dtype)
                down_tensor = Vh.view(rank, spec.in_dim, spec.kernel[0], spec.kernel[1]).to(dtype)
        else:
            up_tensor = U.to(dtype)
            down_tensor = Vh.to(dtype)

        merged[module + ".lora_up.weight"] = up_tensor.contiguous()
        merged[module + ".lora_down.weight"] = down_tensor.contiguous()
        merged[module + ".alpha"] = torch.tensor(float(rank), dtype=dtype)

    return merged


def merge_into_checkpoint(
    task: str,
    checkpoint_path: str,
    output_path: str,
    lora_paths: Sequence[str],
    ratios: Optional[Sequence[float]],
    include_patterns: Optional[Sequence[Optional[str]]],
    exclude_patterns: Optional[Sequence[Optional[str]]],
    device: torch.device,
    dtype_override: Optional[str],
) -> None:
    if not lora_paths:
        logger.info("No LoRAs supplied for %s. Copying checkpoint to %s", checkpoint_path, output_path)
        shutil.copy2(checkpoint_path, output_path)
        return

    config = WAN_CONFIGS[task]
    dtype = str_to_dtype(dtype_override) if dtype_override else detect_wan_sd_dtype(checkpoint_path)
    if dtype is None:
        raise ValueError("Unable to determine checkpoint dtype. Use --dtype to specify it explicitly.")

    lora_states = _load_lora_states(lora_paths, include_patterns, exclude_patterns)
    ratios_list = _ensure_ratios(lora_paths, ratios)

    logger.info("Loading base model from %s", checkpoint_path)
    model = load_wan_model(
        config,
        device,
        checkpoint_path,
        attn_mode="torch",
        split_attn=False,
        loading_device=device,
        dit_weight_dtype=dtype,
        fp8_scaled=False,
        lora_weights_list=lora_states,
        lora_multipliers=ratios_list,
        use_scaled_mm=False,
    )

    model.to("cpu")
    clean_memory_on_device(device)

    logger.info("Saving merged checkpoint to %s", output_path)
    mem_eff_save_file(model.state_dict(), output_path)
    del model


def merge_loras_to_single(
    models: Sequence[str],
    ratios: Optional[Sequence[float]],
    output_path: str,
    target_rank: Optional[int],
    target_conv_rank: Optional[int],
    clamp_quantile: Optional[float],
    include_patterns: Optional[Sequence[Optional[str]]],
    exclude_patterns: Optional[Sequence[Optional[str]]],
    metadata_kwargs: Dict[str, Optional[str]],
    dtype: torch.dtype,
) -> None:
    if not models:
        raise ValueError("At least one LoRA model is required.")

    ratios_list = _ensure_ratios(models, ratios)
    lora_states = _load_lora_states(models, include_patterns, exclude_patterns)
    merged_state = _merge_loras_to_state_dict(
        lora_states,
        ratios_list,
        target_rank,
        target_conv_rank,
        clamp_quantile,
        dtype,
    )

    if not merged_state:
        raise ValueError("No overlapping LoRA modules found across the supplied adapters.")

    merged_from = sai_model_spec.build_merged_from(list(models))
    metadata = sai_model_spec.build_metadata(
        merged_state,
        architecture=metadata_kwargs.pop("architecture"),
        timestamp=time.time(),
        title=metadata_kwargs.get("title"),
        reso=None,
        author=metadata_kwargs.get("author"),
        description=metadata_kwargs.get("description"),
        license=metadata_kwargs.get("license"),
        tags=metadata_kwargs.get("tags"),
        merged_from=merged_from,
        timesteps=None,
        is_lora=True,
    )

    logger.info("Saving merged LoRA to %s", output_path)
    save_file(merged_state, output_path, metadata=metadata)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Wan 2.2 LoRA merge helpers")
    subparsers = parser.add_subparsers(dest="command", required=True)

    chk = subparsers.add_parser("checkpoint", help="Merge LoRAs into Wan checkpoints")
    chk.add_argument("--task", required=True, choices=sorted(WAN_CONFIGS.keys()), help="Wan task id (e.g. t2v-A14B)")
    chk.add_argument("--dit-low", required=True, help="Low-noise DiT checkpoint path")
    chk.add_argument("--output-low", required=True, help="Output path for the merged low-noise checkpoint")
    chk.add_argument("--dit-high", default=None, help="High-noise DiT checkpoint path")
    chk.add_argument("--output-high", default=None, help="Output path for the merged high-noise checkpoint")
    chk.add_argument("--loras", nargs="*", default=None, help="LoRAs applied to both checkpoints")
    chk.add_argument("--ratios", type=float, nargs="*", default=None, help="Ratios for --loras")
    chk.add_argument("--loras-low", nargs="*", default=None, help="LoRAs applied only to the low-noise checkpoint")
    chk.add_argument("--ratios-low", type=float, nargs="*", default=None, help="Ratios for --loras-low")
    chk.add_argument("--loras-high", nargs="*", default=None, help="LoRAs applied only to the high-noise checkpoint")
    chk.add_argument("--ratios-high", type=float, nargs="*", default=None, help="Ratios for --loras-high")
    chk.add_argument("--include", nargs="*", default=None, help="Regex include patterns per LoRA (optional)")
    chk.add_argument("--exclude", nargs="*", default=None, help="Regex exclude patterns per LoRA (optional)")
    chk.add_argument("--device", default="cpu", help="Device used during merging (default: cpu)")
    chk.add_argument("--dtype", default=None, help="Override checkpoint dtype (float32, fp16, bf16, ...)")

    lora = subparsers.add_parser("lora", help="Merge multiple Wan LoRAs into one")
    lora.add_argument("--models", nargs="+", required=True, help="Input LoRA paths")
    lora.add_argument("--ratios", type=float, nargs="*", default=None, help="Blend ratios for the input LoRAs")
    lora.add_argument("--output", required=True, help="Output LoRA path")
    lora.add_argument("--target-rank", type=int, default=None, help="Target rank for linear layers")
    lora.add_argument("--target-conv-rank", type=int, default=None, help="Target rank for conv layers (k>1)")
    lora.add_argument(
        "--clamp-quantile",
        type=float,
        default=0.99,
        help="Clamp SVD factors to this symmetric quantile (set to 1 to disable)",
    )
    lora.add_argument("--include", nargs="*", default=None, help="Regex include patterns per LoRA")
    lora.add_argument("--exclude", nargs="*", default=None, help="Regex exclude patterns per LoRA")
    lora.add_argument("--title", default=None, help="Metadata title")
    lora.add_argument("--author", default=None, help="Metadata author")
    lora.add_argument("--description", default=None, help="Metadata description")
    lora.add_argument("--license", default=None, help="Metadata license")
    lora.add_argument("--tags", default=None, help="Metadata tags")
    lora.add_argument(
        "--architecture",
        default=sai_model_spec.ARCHITECTURE_WAN,
        help="Architecture id for metadata (default: Wan)",
    )
    lora.add_argument(
        "--dtype",
        default="float32",
        help="Computation dtype for merging (float32 recommended)",
    )

    return parser


def _resolve_lora_args(common: Optional[Sequence[str]], specific: Optional[Sequence[str]]) -> List[str]:
    if specific is not None:
        return list(specific)
    return list(common or [])


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "checkpoint":
        device = torch.device(args.device)
        common_loras = args.loras or []
        common_ratios = _ensure_ratios(common_loras, args.ratios)
        include_patterns = args.include
        exclude_patterns = args.exclude

        low_loras = _resolve_lora_args(common_loras, args.loras_low)
        low_ratios = args.ratios_low if args.ratios_low is not None else (common_ratios if args.loras_low is None else None)
        merge_into_checkpoint(
            task=args.task,
            checkpoint_path=args.dit_low,
            output_path=args.output_low,
            lora_paths=low_loras,
            ratios=low_ratios,
            include_patterns=include_patterns,
            exclude_patterns=exclude_patterns,
            device=device,
            dtype_override=args.dtype,
        )

        if args.dit_high:
            if not args.output_high:
                raise ValueError("--output-high is required when --dit-high is provided.")
            high_loras = _resolve_lora_args(common_loras, args.loras_high)
            high_ratios = args.ratios_high if args.ratios_high is not None else (
                common_ratios if args.loras_high is None else None
            )
            merge_into_checkpoint(
                task=args.task,
                checkpoint_path=args.dit_high,
                output_path=args.output_high,
                lora_paths=high_loras,
                ratios=high_ratios,
                include_patterns=include_patterns,
                exclude_patterns=exclude_patterns,
                device=device,
                dtype_override=args.dtype,
            )

    elif args.command == "lora":
        dtype = str_to_dtype(args.dtype, default_dtype=torch.float32)
        clamp = args.clamp_quantile
        if clamp is not None and clamp >= 1.0:
            clamp = None
        metadata_kwargs = {
            "architecture": args.architecture,
            "title": args.title,
            "author": args.author,
            "description": args.description,
            "license": args.license,
            "tags": args.tags,
        }
        merge_loras_to_single(
            models=args.models,
            ratios=args.ratios,
            output_path=args.output,
            target_rank=args.target_rank,
            target_conv_rank=args.target_conv_rank,
            clamp_quantile=clamp,
            include_patterns=args.include,
            exclude_patterns=args.exclude,
            metadata_kwargs=metadata_kwargs,
            dtype=dtype,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
