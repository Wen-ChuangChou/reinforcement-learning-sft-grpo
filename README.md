# Open R1

## Overview

This repository provides a reproducible workflow for training and evaluating Hugging Face’s [open-r1](https://github.com/huggingface/open-r1) model in a high-performance computing (HPC) environment that differs from the one used by the original developers.

While the original `open-r1` repository assumes access to a node with 8×H100 GPUs, many HPC setups offer nodes with only 4 GPUs. This guide demonstrates how to adapt the training process to nodes with 4 GPUs. In particular, the provided configuration supports training across 2 nodes, each equipped with 4×H100 GPUs.

Since Open R1 is an actively developed project, the upstream repository changes frequently and the official README may not always reflect the latest updates. This branch targets a specific commit of the original repository, and the steps provided here are tailored accordingly to ensure reproducibility.

## Installation

Dependencies and exact resolved versions (Python `3.14`, PyTorch `2.14.0+cu132`, `vllm==0.35.0`, `transformers==5.25.1`, `trl==1.20.0`, `deepspeed==0.20.3`, `flash-attn==2.8.3.post2`) are pinned in [`pyproject.toml`](pyproject.toml) and [`uv.lock`](uv.lock) via [`uv`](https://github.com/astral-sh/uv).

### Generic Linux (`x86_64`, CUDA 13.2)

1. Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/) if not already available:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
   *(Or install it inside an existing Python via `pip install --user uv`.)*

2. Create and populate `env/openr1` from the lockfile:
   - **Recommended (`make install`):**
     ```bash
     make install
     source env/openr1/bin/activate
     ```
   - **Or run `uv sync` manually in two steps** (the first sync installs `torch==2.14.0+cu132`, which `flash-attn` needs when building from source with `--no-build-isolation`):
     ```bash
     UV_PROJECT_ENVIRONMENT=env/openr1 uv sync --locked --no-extra flash-attn --python 3.14
     UV_PROJECT_ENVIRONMENT=env/openr1 uv sync --locked --extra flash-attn --python 3.14
     source env/openr1/bin/activate
     ```
   > [!NOTE]
   > `flash-attn==2.8.3.post2` is built from source if no prebuilt wheel matches your Python/CUDA ABI (ensure `nvcc` for CUDA 13.2 is on `PATH`). If you have a local wheel cache, `make install` automatically checks `WHEEL_CACHE_DIR` (or pass `--find-links <wheel_dir>` to `uv pip install`).

3. Verify the installation:
   ```bash
   python -c "import open_r1, torch, transformers, trl, vllm, deepspeed, flash_attn; print(torch.__version__, transformers.__version__, trl.__version__, vllm.__version__, flash_attn.__version__)"
   ```

4. **Updating or exporting the freeze configuration:**
   - Update [`uv.lock`](uv.lock) after editing [`pyproject.toml`](pyproject.toml): `make lock` (runs `uv lock`)
   - Export a flat pip-compatible freeze file if needed: `uv export --locked --all-extras --no-emit-project > requirements-lock.txt`

### ZIH Capella HPC Setup

1. Load the cluster toolchain modules (Python `3.14.2` and `CUDA 13.2.0`):
   ```bash
   module load release/2026 GCCcore/15.2.0 Python/3.14.2 CUDA/13.2.0
   ```

2. Ensure `uv` is installed (only needed once per user account):
   ```bash
   pip install --user uv
   ```
   *(If `~/.local/bin` is not on your `PATH`, add `export PATH="$HOME/.local/bin:$PATH"`.)*

3. Build `env/openr1` from `uv.lock` (matching [slurm/my_train.slurm](slurm/my_train.slurm)):
   ```bash
   make install
   source env/openr1/bin/activate
   ```
   - `make install` checks `/data/horse/ws/chou-env/wheels` for the prebuilt `flash_attn-2.8.3.post2-cp314-cp314-linux_x86_64.whl` and installs it in seconds without compiling on the login node.
   - If you ever rebuild without that cached wheel (`WHEEL_CACHE_DIR` missing), run the `flash-attn` step on an interactive `capella` GPU node rather than the login node.

4. Verify imports and CLIs:
   ```bash
   which python trl accelerate vllm deepspeed
   python -c "import open_r1, torch, transformers, trl, vllm, deepspeed, flash_attn; print(torch.__version__, transformers.__version__, trl.__version__, vllm.__version__, flash_attn.__version__)"
   ```
   *(On login nodes without GPUs, PyTorch/DeepSpeed NVML CPU-fallback warnings during import are expected.)*

   > [!NOTE]
   > Legacy `lighteval` evaluation scripts (such as `slurm/quick_evaluate.slurm`) are kept separate from this `vllm==0.35.0` training lockfile (use `env/openr1_old` or a dedicated eval venv).

## Training models

> [!NOTE]  
> The training setup below is configured for **2 nodes**, each equipped with **4×H100 (80GB)** GPUs.  
> For different hardware configurations or topologies, adjust the per-device batch size and the number of gradient accumulation steps to maintain the same **global batch size**.

> **Global Batch Size** = (Per-Device Batch Size × Number of GPUs) × Gradient Accumulation Steps

To perform supervised fine-tuning (SFT) using DeepSpeed ZeRO-3 on 2 nodes, run the following command:

```bash
sbatch slurm/quick_sfttrain.slurm
```
This script fine-tunes the `Qwen2.5-Math-7B-Instruct` model on the `OpenR1-Math-220k` dataset using configurations optimized for multi-node training.OpenR1-Math-220k dataset using configurations optimized for multi-node training.

## Evaluating models

Once training is complete, model evaluation is performed using [`lighteval`](https://github.com/huggingface/lighteval).

To run evaluation on 1 nodes with 4GPUs, use the following Slurm command:

```bash
sbatch slurm/quick_evaluate.slurm
```

This script evaluates the fine-tuned model on the `MATH-500` benchmark dataset. The results will be saved in the `data\evals` directory.

## Results

The following table presents the pass@1 accuracy of different models on the `AIME 2024`, `MATH-500`, and `GPQA Diamond` benchmarks. Evaluation followed the script described above.

The `Qwen2.5-Math-7B-Instruct` model was fine-tuned on `OpenR1-Math-220k` (reasoning data distilled from DeepSeek-R1), resulting in a substantial performance gain on the AIME 2024 benchmark—from **13.3%** to **56.7%** pass@1 accuracy, matching the official `DeepSeek-R1-Distill-Qwen-7B` model released in the DeepSeek-R1 paper under the same evaluation setup.

- **Original (before training):** Base `Qwen2.5-Math-7B-Instruct` checkpoint prior to SFT.
- **Fine-tuned (DeepSeek-R1 distilled data):** `Qwen2.5-Math-7B-Instruct` trained with reasoning traces distilled from DeepSeek-R1 (`OpenR1-Math-220k`).
- **Official Distill Reference (`DeepSeek-R1-Distill-Qwen-7B`):** Official model from the DeepSeek-R1 paper using the same distillation method, evaluated here to verify reproducibility.

<div align="center">
  <table>
    <thead>
      <tr>
        <th style="text-align:center;">Model</th>
        <th style="text-align:center;">AIME 2024<br>pass@1</th>
        <th style="text-align:center;">MATH-500<br>pass@1</th>
        <th style="text-align:center;">GPQA Diamond<br>pass@1</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td style="text-align:center;">Qwen2.5-Math-7B-Instruct<br>(Before training / Original)</td>
        <td style="text-align:center;">13.3</td>
        <td style="text-align:center;">80.2</td>
        <td style="text-align:center;">28.3</td>
      </tr>
      <tr>
        <td style="text-align:center;">Qwen2.5-Math-7B-Instruct<br>(Fine-tuned on DeepSeek-R1 distilled data)</td>
        <td style="text-align:center;">56.7</td>
        <td style="text-align:center;">89.8</td>
        <td style="text-align:center;">54.5</td>
      </tr>
      <tr>
        <td style="text-align:center;">DeepSeek-R1-Distill-Qwen-7B<br>(Official DeepSeek-R1 reference)</td>
        <td style="text-align:center;">53.3</td>
        <td style="text-align:center;">93.2</td>
        <td style="text-align:center;">53.0</td>
      </tr>
    </tbody>
  </table>
</div>


## Acknowledgements

I would like to thank all the contributors to the [open-r1](https://github.com/huggingface/open-r1) project for their valuable work. I am also grateful to the Center for Information Services and High Performance Computing — [Zentrum für Informationsdienste und Hochleistungsrechnen (ZIH)] at TU Dresden — for providing access to its facilities for high-throughput computations.
