# WAN 2.2 LoRA Merging Guide

This guide explains how to use `merge_wan2_lora.py` to bake Wan 2.2 LoRAs into checkpoints and how to condense several LoRAs into a single "super" adapter with maximum quality and safe VRAM usage.

The script lives at `merge_wan2_lora.py`. It ships with two subcommands:

- `checkpoint` — folds one or more LoRAs directly into Wan checkpoints (low-noise and/or high-noise models).
- `lora` — fuses multiple Wan LoRAs into a new LoRA with optional rank compression and metadata injection.

## Requirements

- Python 3.10+
- PyTorch (the same build you use for Wan training/inference)
- `safetensors` and the core `musubi_tuner` dependencies (already present in this repo)
- Wan 2.2 checkpoints downloaded (low/high noise pairs)
- All input LoRAs trained on **exactly the same Wan base variant** (e.g. t2v-A14B). Mixing variants (T2V vs I2V, 14B vs 5B, Wan vs Hunyuan) will produce shape mismatches.

## Quality Checklist Before Merging

1. **Variant parity** – ensure every LoRA and checkpoint uses the same task (`t2v-A14B`, `i2v-A14B`, etc.), resolution, and data type.
2. **Clean weights** – prefer LoRAs exported post-EMA or with housekeeping (no stray optimizer states).
3. **Decide weighting strategy** – start with linear weights (e.g. 0.6 / 0.4) then iterate using CAT/TIES/LEGO-style ratios if needed (see `info.md` for theory and references).
4. **Module scope** – use `--include` / `--exclude` regexes to restrict merges to specific Wan blocks (e.g. cross-attn only) for targeted style vs. motion control.
5. **Quantization awareness** – script loads checkpoints in their native dtype and defaults to CPU to avoid FP8 issues. If your base is fp8-scaled (unsupported for 14B), convert to bf16/fp16 before merging.

## Merge LoRAs into Wan Checkpoints

Bake LoRAs into both low- and high-noise DiT checkpoints so the merged models can run standalone without external LoRA loading.

```bash
python merge_wan2_lora.py checkpoint \
  --task t2v-A14B \
  --dit-low path/to/low_noise.safetensors \
  --output-low path/to/merged_low.safetensors \
  --dit-high path/to/high_noise.safetensors \
  --output-high path/to/merged_high.safetensors \
  --loras style.safetensors motion.safetensors \
  --ratios 0.6 0.4 \
  --device cpu
```

Tips:

- `--device cpu` (default) keeps everything off GPU for minimal VRAM; switch to `cuda` only if you have ample headroom (>24GB) and want faster merges.
- Use `--loras-low` / `--loras-high` (plus matching ratios) to diverge LoRA stacks for each noise model (e.g. stronger motion only on high-noise).
- After merging, run a quick inference using the merged checkpoints to validate output quality and ensure timesteps boundary (default 0.875 for T2V) remains correct.

## Create a "Super" LoRA from Multiple LoRAs

Condense several LoRAs into one adapter. Great for sharing a combined style/motion pack or reducing runtime overhead.

```bash
python merge_wan2_lora.py lora \
  --models style.safetensors motion.safetensors lighting.safetensors \
  --ratios 0.5 0.3 0.2 \
  --target-rank 16 \
  --target-conv-rank 24 \
  --clamp-quantile 0.99 \
  --output super_lora.safetensors \
  --title "WAN 2.2 Super LoRA" \
  --author "Your Name" \
  --tags "wan2.2,style,motion"
```

How it works:

1. LoRA deltas are weighted, added, and SVD-recompressed layer by layer.
2. `--target-rank` controls linear layers; `--target-conv-rank` sets ranks for spatial conv kernels (>1x1).
3. `--clamp-quantile` (0–1) trims extreme singular vectors to prevent exploding weights; set to 1.0 to disable.
4. Metadata (title, author, license, tags) is saved into the safetensors header for downstream provenance.

## VRAM & Performance Considerations

- **Default is safe**: the script loads checkpoints on CPU, merges there, then writes output. GPU VRAM stays untouched unless you opt into `--device cuda`.
- **Sequential handling**: when both low- and high-noise checkpoints are supplied, they are processed one at a time to avoid doubling memory requirements.
- **LoRA loading**: state dicts are processed on CPU and only moved to the chosen device during merge; no large all-at-once copies.
- **Cleanup**: `clean_memory_on_device` is triggered after each checkpoint merge to release GPU memory if you used CUDA.
- For extremely large merges (dozens of LoRAs), consider running on machines with high RAM to hold all state dicts concurrently, or merge in batches (combine a few LoRAs into an intermediate adapter, then merge those adapters).

## Validation Workflow

1. **Hash & metadata** – check the output safetensors metadata (e.g. via `safetensors-cli`) to ensure merged-from titles and timestamps look correct.
2. **Sanity inference** – run Wan inference with the merged checkpoint or apply the new LoRA to verify prompt behavior, motion, and identity retention.
3. **Compare outputs** – generate a small benchmark set with the original LoRA combination and with the merged artifact to confirm parity.
4. **Archive inputs** – keep copies of original LoRAs/checkpoints and the command used for reproducibility.

## Troubleshooting

- `ValueError: Module ... incompatible shapes` – indicates at least one LoRA targets a different layer layout. Re-check that all LoRAs come from the same Wan release/task.
- `RuntimeError: OOM` on GPU – rerun with `--device cpu`, or ensure your GPU has enough VRAM for full-model loading plus temporary buffers (~20GB for bf16 14B models).
- Unwanted features (e.g. motion overpowered) – adjust weight ratios; try lowering motion LoRA weight or excluding certain blocks via regex include/exclude.
- Quality loss after merging – increase target ranks, disable clamping, or adopt conflict-aware weighting (TIES/LEGO) by pre-processing individual LoRAs before running the script.

Feel free to adapt the commands for your own workflows—this script is designed to keep merges reproducible, metadata-rich, and memory-safe.
