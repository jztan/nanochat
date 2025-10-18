# My nanochat Learning Journey

## Setup (2025-10-18)

### Environment Setup ✅
- **Platform**: macOS (Apple Silicon - arm64)
- **Branch**: `cpu-mps-dev` (for macOS/MPS support)
- **Python**: 3.10.17
- **PyTorch**: 2.9.0 (macOS compatible)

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
- [ ] Download a small dataset shard
- [ ] Train a tiny tokenizer (50M chars)
- [ ] Train a minimal model (d2 or d4) on MPS
- [ ] Understand the model architecture by reading `gpt.py`
- [ ] Explore the inference engine

### Long-term
- [ ] Understand the full training pipeline
- [ ] Train a small model end-to-end
- [ ] Experiment with different model sizes
- [ ] Understand the evaluation metrics

---

## Key Learnings

### Architecture Highlights
- **Model**: Transformer decoder-only
- **Special features**:
  - Rotary embeddings (RoPE) instead of positional embeddings
  - QK normalization
  - ReLU² activation in MLP
  - Multi-Query Attention (MQA)
  - Logits softcapping (softcap=15)
- **Optimizers**: Dual setup (Muon for matrices, AdamW for embeddings)

### Training Pipeline
1. Tokenizer training (BPE, 65K vocab)
2. Base pretraining (FineWeb dataset)
3. Midtraining (conversation format + tool use)
4. Supervised finetuning (SmolTalk)
5. Reinforcement learning (optional, GSM8K only)

### Platform Notes
- MPS/CPU is 10-100x slower than CUDA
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

- [ ] How does the KV cache dynamic growth work?
- [ ] What's the difference between Muon and AdamW optimizers?
- [ ] How does the tool use (calculator) work in practice?
- [ ] What's the actual performance difference between d20 and d26 models?
- [ ] How does the evaluation work for CORE metrics?

---

## Experiments Log

### Experiment 1: [Planned]
**Goal**: Train a tiny tokenizer on small dataset

**Setup**:
```bash
python -m nanochat.dataset -n 1
python -m scripts.tok_train --max_chars=50000000
```

**Results**: TBD

---

### Experiment 2: [Planned]
**Goal**: Train minimal model (d2 or d4) on MPS

**Setup**:
```bash
python -m scripts.base_train -- --depth=4 --device_batch_size=2 --device_type=mps --num_iterations=100
```

**Results**: TBD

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
-

---

_Last updated: 2025-10-18_
