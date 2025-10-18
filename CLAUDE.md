# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

nanochat is a full-stack implementation of an LLM like ChatGPT in a single, minimal, hackable codebase. It includes the entire pipeline: tokenization, pretraining, finetuning, evaluation, inference, and web serving.

**Key Philosophy**: This is NOT an exhaustively configurable LLM framework. It is a single, cohesive, minimal, readable, hackable "strong baseline" designed to be maximally forkable. Avoid giant configuration objects, model factories, or if-then-else complexity.

## Common Commands

### Environment Setup

#### Standard Setup (Linux with CUDA)
```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create virtual environment
uv venv

# Install dependencies
uv sync

# Activate environment
source .venv/bin/activate
```

#### macOS / CPU Setup
For running on macOS (Apple Silicon/Intel) or CPU-only machines, use the CPU/MPS branch:

```bash
# Install Rust (required for tokenizer)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"

# Clone and checkout CPU/MPS branch
git remote add upstream https://github.com/karpathy/nanochat.git
git fetch upstream
git checkout -b cpu-mps-local upstream/cpu-mps-dev

# Install dependencies (will use macOS-compatible PyTorch)
uv venv
uv sync
source .venv/bin/activate
```

**Note**: See PR #88 for macOS support status. Training on CPU/MPS is much slower than GPU - suitable for exploration and small experiments only.

### Build Rust Tokenizer
```bash
# Build the rustbpe tokenizer (required before training)
uv run maturin develop --release --manifest-path rustbpe/Cargo.toml
```

### Verify Installation
```bash
# Test that everything is set up correctly
python -m pytest tests/test_rustbpe.py -v -s

# Quick verification (macOS)
python -c "import torch; import rustbpe; print('✅ torch:', torch.__version__); print('✅ MPS available:', torch.backends.mps.is_available())"

# Quick verification (CUDA)
python -c "import torch; import rustbpe; print('✅ torch:', torch.__version__); print('✅ CUDA available:', torch.cuda.is_available())"
```

### Testing
```bash
# Run all tests
python -m pytest tests/ -v -s

# Run specific test file
python -m pytest tests/test_rustbpe.py -v -s

# Run slow tests
python -m pytest tests/ -v -s -m slow

# Skip slow tests
python -m pytest tests/ -v -s -m "not slow"
```

### Training Commands

#### Full Pipeline (Speedrun - ~4 hours on 8XH100)
```bash
# Simple launch
bash speedrun.sh

# In screen session with logging
screen -L -Logfile speedrun.log -S speedrun bash speedrun.sh

# With wandb logging
WANDB_RUN=speedrun bash speedrun.sh
```

#### Individual Training Stages
```bash
# Train tokenizer
python -m scripts.tok_train --max_chars=2000000000

# Evaluate tokenizer
python -m scripts.tok_eval

# Base model pretraining (distributed across 8 GPUs)
torchrun --standalone --nproc_per_node=8 -m scripts.base_train -- --depth=20

# Base model pretraining (single GPU)
python -m scripts.base_train -- --depth=20

# Base model pretraining on macOS with MPS (Apple Silicon)
python -m scripts.base_train -- --depth=4 --device_batch_size=2 --device_type=mps --num_iterations=100

# Base model pretraining on CPU
python -m scripts.base_train -- --depth=4 --device_batch_size=2 --device_type=cpu --num_iterations=100

# Midtraining (conversation format teaching)
torchrun --standalone --nproc_per_node=8 -m scripts.mid_train

# Supervised finetuning
torchrun --standalone --nproc_per_node=8 -m scripts.chat_sft

# Reinforcement learning (optional, GSM8K only)
torchrun --standalone --nproc_per_node=8 -m scripts.chat_rl
```

#### Adjusting Model Size
```bash
# For larger models (e.g., d26 instead of d20), reduce device_batch_size to avoid OOM:
torchrun --standalone --nproc_per_node=8 -m scripts.base_train -- --depth=26 --device_batch_size=16
```

### Evaluation Commands
```bash
# Evaluate base model on CORE tasks
torchrun --standalone --nproc_per_node=8 -m scripts.base_eval

# Evaluate base model loss
torchrun --standalone --nproc_per_node=8 -m scripts.base_loss

# Evaluate chat model (mid/sft/rl)
torchrun --standalone --nproc_per_node=8 -m scripts.chat_eval -- -i sft

# Evaluate specific task only
torchrun --standalone --nproc_per_node=8 -m scripts.chat_eval -- -i sft -a GSM8K
```

### Inference Commands
```bash
# Chat via CLI (interactive)
python -m scripts.chat_cli

# Chat via CLI with prompt
python -m scripts.chat_cli -p "Why is the sky blue?"

# Chat via web UI (single GPU)
python -m scripts.chat_web

# Chat via web UI (multi-GPU with data parallelism)
python -m scripts.chat_web --num-gpus 4

# Specify model source/checkpoint
python -m scripts.chat_web -i sft  # or mid, rl
python -m scripts.chat_web -g model_tag -s step_number
```

### Data Management
```bash
# Download dataset shards
python -m nanochat.dataset -n 240  # downloads 240 shards (~24GB)
```

### Reporting
```bash
# Reset report (clears and writes header)
python -m nanochat.report reset

# Generate full report from all sections
python -m nanochat.report generate

# View report (created during runs)
cat report.md
```

## Architecture Overview

### Pipeline Stages

The training pipeline follows this sequence:

1. **Tokenizer Training** (`scripts/tok_train.py`)
   - Trains BPE tokenizer on ~2B characters
   - Vocabulary size: 2^16 = 65536 tokens
   - Special tokens for conversation formatting and tool use

2. **Base Model Pretraining** (`scripts/base_train.py`)
   - Trains Transformer from scratch on web text
   - Uses FineWeb dataset (HuggingFace)
   - Chinchilla ratio: 20 tokens per parameter

3. **Midtraining** (`scripts/mid_train.py`)
   - Teaches conversation format (user/assistant turns)
   - Introduces tool use (python calculator)
   - Uses multiple-choice and conversation datasets

4. **Supervised Finetuning** (`scripts/chat_sft.py`)
   - Domain adaptation on conversational data
   - Uses SmolTalk dataset

5. **Reinforcement Learning** (`scripts/chat_rl.py`)
   - Optional stage, currently only for GSM8K math reasoning
   - Uses binary reward signal

### Core Components

#### Model Architecture (`nanochat/gpt.py`)
- Transformer decoder-only architecture
- Notable features:
  - Rotary embeddings (RoPE) instead of absolute positional embeddings
  - QK normalization
  - Untied weights for token embedding and lm_head
  - ReLU² activation in MLP
  - No learnable parameters in RMSNorm
  - No bias in linear layers
  - Multi-Query Attention (MQA) support for efficient inference
  - Logits softcapping (softcap=15)

- Model sizing (by depth):
  - `depth` parameter controls model size
  - `model_dim = depth * 64` (aspect ratio of 64)
  - `num_heads = max(1, (model_dim + 127) // 128)` (head_dim=128)
  - Example: d20 → 1280 dim → 10 heads → 561M parameters

#### Optimizers
- **Muon** for linear layer weights (`nanochat/muon.py`)
  - Custom optimizer for matrix parameters
  - Default LR: 0.02, momentum: 0.95

- **AdamW** for embeddings and lm_head (`nanochat/adamw.py`)
  - Embedding LR: 0.2
  - Unembedding LR: 0.004
  - Learning rates scale with ∝1/√(model_dim/768)

#### Inference Engine (`nanochat/engine.py`)
- Efficient KV cache implementation with dynamic growth
- Batch generation with shared prefill
- Tool use state machine (python calculator)
- Proper UTF-8 handling for streaming

#### Tokenizer (`nanochat/tokenizer.py`)
Two implementations:
1. **RustBPE** (`rustbpe/`) - Fast Rust implementation for training
2. **HuggingFace Tokenizer** - Fallback implementation

Special tokens:
- `<|bos|>` - Beginning of sequence
- `<|user_start|>`, `<|user_end|>` - User messages
- `<|assistant_start|>`, `<|assistant_end|>` - Assistant messages
- `<|python_start|>`, `<|python_end|>` - Python tool invocation
- `<|output_start|>`, `<|output_end|>` - Tool outputs

#### Evaluation Tasks (`tasks/`)
- **CORE**: Base model benchmark (8 datasets)
- **ARC-Challenge/Easy**: Question answering
- **GSM8K**: Math word problems
- **HumanEval**: Code generation
- **MMLU**: Multitask language understanding
- **ChatCORE**: Conversation quality metric

### Distributed Training
- Uses PyTorch DDP (DistributedDataParallel)
- Launch with `torchrun --standalone --nproc_per_node=N`
- Automatic gradient accumulation to maintain total batch size
- Custom distributed optimizers: `DistMuon`, `DistAdamW`

### Web Server (`scripts/chat_web.py`)
- FastAPI-based server with data parallelism
- Worker pool: distributes requests across multiple GPUs
- Each GPU loads a full model copy
- Streaming responses with proper UTF-8 handling
- Abuse prevention limits built-in
- Endpoints:
  - `GET /` - Chat UI
  - `POST /chat/completions` - Chat API (streaming)
  - `GET /health` - Health check
  - `GET /stats` - Worker pool stats

### Checkpoint Management (`nanochat/checkpoint_manager.py`)
- Checkpoints saved to `~/.cache/nanochat/` (or `$NANOCHAT_BASE_DIR`)
- Directory structure: `{source}/{model_tag}/step_{step:08d}.pt`
- Sources: base, mid, sft, rl
- Metadata includes model config and training info

### Configuration (`nanochat/configurator.py`)
- CLI arguments override script defaults
- Pattern: Define config keys in script, then `exec()` configurator
- All training scripts follow this pattern for consistency

## Important Conventions

### Model Depth Naming
- Models are referred to by depth (e.g., "d20", "d26", "d32")
- d20 = 561M parameters (speedrun default)
- d26 = ~1.9B parameters (GPT-2 grade)

### Memory Management
- Primary tunable: `--device_batch_size`
- Reduce this parameter if you hit OOM (32 → 16 → 8 → 4 → 2 → 1)
- Gradient accumulation automatically compensates to maintain total batch size

### Data Requirements
- Pretraining needs ~20 tokens per parameter (Chinchilla)
- Each data shard ≈ 250M characters ≈ 100MB compressed
- For d20 (561M params): need ~216 shards (~22GB)
- For d26: need ~450 shards

### Environment Variables
- `NANOCHAT_BASE_DIR` - Override default cache directory
- `OMP_NUM_THREADS=1` - Set in training scripts
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` - Memory optimization
- `WANDB_RUN` - Enable wandb logging (set to "dummy" to disable)

### Single GPU vs Multi-GPU
- All scripts work on single GPU by omitting `torchrun`
- Single GPU produces nearly identical results (uses gradient accumulation)
- Training time scales linearly with GPU count

### Platform Support

#### CUDA GPUs (Primary Target)
- Full performance and features
- Tested on 8×H100, 8×A100 nodes
- Requires 80GB VRAM per GPU for d20 at default batch size
- Use `--device_type=cuda` (default)

#### Apple Silicon / MPS (Experimental)
- Available on CPU/MPS branch (PR #88)
- Much slower than CUDA (~10-100x depending on operation)
- Good for code exploration and tiny model experiments
- Use `--device_type=mps` flag
- Keep models very small (depth=2 to depth=6)
- Reduce batch sizes significantly

#### CPU (Experimental)
- Available on CPU/MPS branch (PR #88)
- Very slow, not recommended for actual training
- Useful for testing and code exploration only
- Use `--device_type=cpu` flag

## Dataset Information
- **Pretraining**: FineWeb (HuggingFace)
- **Midtraining**: Multiple choice + conversation datasets
- **SFT**: SmolTalk (HuggingFace)
- **RL**: GSM8K

## User Learning Journal

This repository contains `MY_NOTES.md` - a personal learning journal tracking:
- Setup and installation experiences
- Training experiments and results
- Research findings on MPS/Apple Silicon performance
- Questions and observations

When working with this user, respect their learning process and update `MY_NOTES.md` with:
- Experiment results and findings
- Performance benchmarks
- Lessons learned
- Research discoveries

## Contribution Guidelines

### Commit Messages
- Write clear, descriptive commit messages
- **NEVER** include AI attribution messages like "Generated with Claude Code" or "Co-Authored-By: Claude" in commit messages
- Focus on what changed and why

### Code Style
- Follow the minimalist philosophy - keep code simple and readable
- No unnecessary abstractions or configuration complexity
- **NEVER** add AI attribution comments in code files

## Known Gotchas
- Must build Rust tokenizer before training
- **macOS/CPU users**: Must use `cpu-mps-dev` branch, not `master` (different PyTorch config)
- **macOS users**: Must install Rust/Cargo separately before building tokenizer
- Rotary embeddings have a 10x buffer (seq_len * 10) - asserts if exceeded
- Model operates in bfloat16 with autocast, but logits computed in fp32/tf32
- KV cache dynamically grows in 1024-token chunks
- Tool use only supports calculator (safe eval of arithmetic expressions)
- Training on MPS/CPU is 10-100x slower than CUDA - only use for small experiments
