# Nova3500 # Nova3500 NNUE 1.0

An original UCI chess engine built from scratch on Android (Termux) and trained on cloud GPUs.

## Technical Specifications
- **Evaluation:** Custom NNUE `(768 -> 512)x2 -> 1` with **SCReLU** (Squared Clipped ReLU) activation and incremental accumulator updates.
- **Training Data:** 100% original self-play dataset generated independently and trained using PyTorch/CUDA.
- **Search:** Principal Variation Search (PVS), Lazy SMP multi-threading (up to 128 threads), Lockless Transposition Table, Null Move Pruning, Late Move Reductions (LMR), Static Eval Correction History, and 1-ply Continuation History.
- **SIMD Acceleration:** Supports AVX2 (x86_64) and ARM NEON.

## UCI Options
- `Hash` (16–4096 MB)
- `Threads` (1–128)
- `Move Overhead` (0–5000 ms)
- `Clear Hash`

## Credits & Acknowledgments
- Move generation and board representation powered by Disservin's [chess-library](https://github.com).
