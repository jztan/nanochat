# My nanochat Learning Journey

## Setup (2025-10-18)

### Environment Setup ✅
- **Platform**: macOS (Apple Silicon M4 Pro - arm64)
- **Branch**: `cpu-mps-dev` (for macOS/MPS support)
- **Python**: 3.10.17
- **PyTorch**: 2.9.0 (macOS compatible)
- **RAM**: 24GB

### Installation Steps Completed
1. ✅ Installed Rust/Cargo (v1.90.0)
2. ✅ Checked out `cpu-mps-dev` branch from upstream
3. ✅ Set up Python virtual environment with `uv`
4. ✅ Installed dependencies (macOS-compatible PyTorch)
5. ✅ Built rustbpe tokenizer with maturin
6. ✅ Verified setup - all tests passing

### Test Results
- `test_rustbpe.py` - All 3 tests passed ✅
- **RustBPE Performance**: 2.57x faster than HuggingFace implementation
- Training time: 0.7250s vs 1.8603s (HuggingFace)

### Documentation Created
- Created `CLAUDE.md` with comprehensive repository guidance
- Added macOS/MPS setup instructions
- Added contribution guidelines (no AI attribution in commits/code)

---

## Goals

### Short-term
- [x] Download small dataset shards (2 shards, ~180MB total)
- [x] Train tokenizer on 100M chars (successful: 26,693 sequences, 3.77s)
- [x] Attempted d2 model training on MPS (stopped after ~5min due to slow compilation)
- [x] Research MPS training performance and realistic time estimates
- [ ] Explore the model architecture by reading `gpt.py`
- [ ] Explore the inference engine interactively
- [ ] Play with tokenizer in Python REPL

### Long-term
- [ ] Understand the full training pipeline
- [ ] Train a small model end-to-end
- [ ] Experiment with different model sizes
- [ ] Understand the evaluation metrics

---

## Key Learnings

### Architecture Deep Dive (Studied 2025-10-18)

#### 1. Rotary Embeddings (RoPE) ✅
**What**: Instead of adding position numbers, rotate query/key vectors based on position
**Why**: Model learns relative positions (distance between words) instead of absolute
**How**: 2D rotation formula applied to pairs of dimensions
- Split dimensions in half: `x1, x2`
- Rotate: `y1 = x1*cos + x2*sin`, `y2 = x1*(-sin) + x2*cos`
- Better for long sequences, used in modern LLMs (LLaMA, etc.)

**Key insight**: The angle between two words tells you their distance!

#### 2. Attention Mechanism (Q, K, V) ✅
**The Core of Transformers** - How each word "looks at" other words

**Three Players**:
- **Query (Q)**: What each word is looking for
- **Key (K)**: What each word "is" (label)
- **Value (V)**: The actual information each word carries

**Attention Formula**: `Attention(Q,K,V) = softmax(Q×K^T / √d) × V`

**Steps**:
1. Match queries to keys (compute similarities)
2. Scale by √d (prevent large values)
3. Softmax (convert to probabilities)
4. Weighted sum of values

**Causal Masking**: `is_causal=True` prevents looking at future words during training

**Multi-Head Attention**: Run 10+ parallel attentions, each learns different patterns
- Head 1: Grammar
- Head 2: Subject/object relationships
- Head 3: Long-range dependencies
- etc.

#### 3. Architecture Components
- **Model**: Transformer decoder-only
- **Special features**:
  - Rotary embeddings (RoPE) instead of positional embeddings
  - QK normalization (normalize queries and keys)
  - ReLU² activation in MLP
  - Multi-Query Attention (MQA) - fewer KV heads for efficiency
  - Logits softcapping (softcap=15)
  - No bias in linear layers
  - RMSNorm with no learnable parameters
- **Optimizers**: Dual setup (Muon for matrices, AdamW for embeddings)

### Training Pipeline
1. Tokenizer training (BPE, 65K vocab)
2. Base pretraining (FineWeb dataset)
3. Midtraining (conversation format + tool use)
4. Supervised finetuning (SmolTalk)
5. Reinforcement learning (optional, GSM8K only)

### Platform Notes - M4 Pro
- **MPS/CPU is 10-100x slower than CUDA** for training
- **M4 Pro advantages**: 2x faster Neural Engine, 273GB/s memory bandwidth (75% more than M3)
- **PyTorch MPS issues on M4**: Recent reports show MPS can be 8x slower than CPU for some ops
- **First iteration compilation**: Very slow (15-30 minutes) on MPS backend
- **Realistic training time for d2 (50 iter)**: 1-2 hours on M4 Pro with PyTorch MPS
- **Recommendation**: Use cloud GPU for actual training, Mac for code exploration
- Keep models tiny for macOS (depth=2 to depth=6)
- Use `--device_type=mps` flag for Apple Silicon
- Reduce `--device_batch_size` for memory constraints

---

## Notes & Observations

### Repository Structure
- `nanochat/` - Core library (model, tokenizer, engine, etc.)
- `scripts/` - Training and inference scripts
- `tasks/` - Evaluation tasks (ARC, GSM8K, HumanEval, MMLU, etc.)
- `rustbpe/` - Rust tokenizer implementation
- `tests/` - Test suite

### Important Files
- `nanochat/gpt.py` - Model architecture (323 lines)
- `nanochat/engine.py` - Inference engine with KV cache (344 lines)
- `nanochat/tokenizer.py` - Tokenizer wrapper
- `scripts/base_train.py` - Base model training
- `scripts/chat_web.py` - Web server with multi-GPU support

### Special Tokens
- `<|bos|>` - Beginning of sequence
- `<|user_start|>`, `<|user_end|>` - User messages
- `<|assistant_start|>`, `<|assistant_end|>` - Assistant messages
- `<|python_start|>`, `<|python_end|>` - Python tool invocation
- `<|output_start|>`, `<|output_end|>` - Tool outputs

---

## Questions to Explore

### Answered ✅
- [x] How do rotary embeddings work? → 2D rotation based on position
- [x] What are Q, K, V in attention? → Query, Key, Value - three transformations of input
- [x] Why multi-head attention? → Each head learns different patterns in parallel
- [x] What is causal masking? → Prevents looking at future words during training

### Still Learning
- [ ] How does Multi-Query Attention (MQA) save memory?
- [ ] How does the KV cache dynamic growth work?
- [ ] What's the difference between Muon and AdamW optimizers?
- [ ] How does the tool use (calculator) work in practice?
- [ ] What's the actual performance difference between d20 and d26 models?
- [ ] How does the evaluation work for CORE metrics?
- [ ] Why ReLU² instead of ReLU or GELU?
- [ ] Why untie embedding and lm_head weights?

---

## Experiments Log

### Experiment 1: Tokenizer Training ✅
**Goal**: Train a tokenizer on small dataset

**Setup**:
```bash
python -m nanochat.dataset -n 2  # Downloaded 2 shards (~180MB)
python -m scripts.tok_train --max_chars=100000000
```

**Results**:
- ✅ **Success!** Trained in 3.77 seconds
- Processed 26,693 sequences, 352,669 unique tokens
- All 65,271 BPE merges completed
- **Lesson**: Need at least 2 shards (last shard reserved for validation)

**Issues encountered**:
- First attempt with 1 shard failed (0 sequences processed)
- `parquets_iter_batched(split="train")` uses all files except last one for validation

---

### Experiment 2: d2 Model Training on MPS ⏸️
**Goal**: Train minimal model (d2, 2 layers) on MPS

**Setup**:
```bash
python -m scripts.base_train --depth=2 --device_batch_size=2 --device_type=mps --num_iterations=50
```

**Results**:
- ⏸️ **Stopped after ~5 minutes** due to slow compilation
- Process consumed 96% CPU and 33+ minutes of CPU time
- No training iterations started (stuck in PyTorch JIT compilation)

**Learnings**:
- PyTorch MPS on M4 Pro has **very slow** first-iteration compilation (15-30 min estimated)
- Total estimated time for 50 iterations: **1-2 hours**
- MPS backend still experimental and not optimized for M4 Pro
- Recent reports (late 2024) show PyTorch MPS can be 8x slower than CPU on M4

**Decision**:
- **Stopped training** - not worth waiting hours for tiny model
- Better to **explore code** and use **cloud GPU** for actual training later

---

## Useful Commands

### Quick Checks
```bash
# Verify setup
python -c "import torch; import rustbpe; print('✅ torch:', torch.__version__); print('✅ MPS:', torch.backends.mps.is_available())"

# Run tests
python -m pytest tests/test_rustbpe.py -v -s
```

### Development
```bash
# Activate environment
source .venv/bin/activate

# Rebuild tokenizer after changes
uv run maturin develop --release --manifest-path rustbpe/Cargo.toml
```

---

## Resources

- **Main Repo**: https://github.com/karpathy/nanochat
- **CPU/MPS PR**: https://github.com/karpathy/nanochat/pull/88
- **Walkthrough**: https://github.com/karpathy/nanochat/discussions/1
- **Hosted Demo**: https://nanochat.karpathy.ai/ (d32 model)

---

## Random Thoughts & Ideas

- The codebase is remarkably clean (~8K lines, 44 files)
- Small enough to paste entire repo to an LLM for questions
- Philosophy: "maximally forkable" - not a framework, but a baseline
- M4 Pro is powerful hardware, but PyTorch MPS support is immature
- Consider Apple's MLX framework as alternative to PyTorch for M4 training
- For learning: code exploration >> waiting for slow training

---

## Research Findings (2025-10-18)

### PyTorch MPS Performance on Apple Silicon

**General Performance**:
- Training: 10-14s per epoch (vs 36-45s CPU) - ~3x faster
- Inference: ~2x faster than CPU for transformers
- nanoGPT on M2: ~3x speedup over CPU when MPS works well

**M4 Pro Specific**:
- Neural Engine: 2x faster than M3 generation
- Memory bandwidth: 273GB/s (75% increase over M3 Pro)
- Token processing: 45% faster than previous generation
- **BUT**: PyTorch MPS can be 8x slower than CPU for some workloads on M4 (late 2024)

**Known Issues**:
- First iteration compilation is **very slow** (15-30 minutes)
- Some PyTorch ops fall back to CPU (slower)
- Incomplete MPS backend implementation
- Memory management issues in some PyTorch versions
- Better supported in PyTorch 2.3.1+

**Benchmarks Comparison**:
| Task | CPU | MPS | MLX |
|------|-----|-----|-----|
| Training (epoch) | 36-45s | 10-14s | 21-27s |
| Inference (batch) | 1700ms | 850ms | 1100ms |

**Recommendation**:
- ✅ Great for: Local development, prototyping, code exploration
- ⚠️ Not ideal for: Production training, large models
- 🚀 Best option: CUDA GPUs still superior for serious training

---

_Last updated: 2025-10-18_
