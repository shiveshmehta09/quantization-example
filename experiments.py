"""Compare ways to shrink a layer of model weights: FP16, INT8 and INT4.

Run: python experiments.py
Writes the shrunken weights to files/experiments/ so the sizes are real.
"""
import os

import numpy as np

# --- Things to change and re-run ---
ROWS, COLS = 1024, 1024   # shape of the fake layer (COLS must divide by GROUP)
GROUP = 32                # weights sharing one scale in the "per group" method
OUTLIER = 1.0             # one unusually large weight; try 0.1 or 5.0
OUT_DIR = "files/experiments"


def make_weights(rng):
    """Fake layer: small weights, rows of differing spread, plus one outlier."""
    row_spread = rng.uniform(0.005, 0.05, size=(ROWS, 1))
    w = (rng.standard_normal((ROWS, COLS)) * row_spread).astype(np.float32)
    w[0, 0] = OUTLIER
    return w


def quantize(w, bits, group):
    """Map each group of weights to integers. Returns (integers, scales)."""
    qmax = 2 ** (bits - 1) - 1              # 127 for INT8, 7 for INT4
    g = w.reshape(-1, group)
    scale = np.abs(g).max(axis=1, keepdims=True) / qmax
    scale[scale == 0] = 1                   # avoid dividing by zero
    q = np.clip(np.round(g / scale), -qmax, qmax).astype(np.int8)
    return q, scale.astype(np.float32)


def dequantize(q, scale, shape):
    """Turn integers back into approximate FP32 weights."""
    return (q * scale).reshape(shape)


def pack_int4(q):
    """Store two 4-bit integers in each byte."""
    u = (q.reshape(-1) + 8).astype(np.uint8)
    return u[0::2] | (u[1::2] << 4)


def unpack_int4(packed):
    u = np.stack([packed & 0x0F, packed >> 4], axis=1).reshape(-1)
    return u.astype(np.int8) - 8


def run_layer(w, x):
    """Multiply weights by inputs, as a model layer does."""
    # NumPy on Apple Silicon can print false overflow warnings here, so hide
    # them and check the result directly instead.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        y = w @ x
    assert np.isfinite(y).all(), "layer output contains inf or nan"
    return y


def save(name, *arrays):
    """Write arrays to one file and return its size in bytes."""
    path = os.path.join(OUT_DIR, name + ".bin")
    with open(path, "wb") as f:
        for a in arrays:
            f.write(a.tobytes())
    return os.path.getsize(path)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(0)
    w = make_weights(rng)
    x = rng.standard_normal((COLS, 64)).astype(np.float32)  # fake layer inputs
    y = run_layer(w, x)

    fp16 = w.astype(np.float16)
    results = [
        ("FP32 (original)", save("fp32", w), w),
        ("FP16", save("fp16", fp16), fp16.astype(np.float32)),
    ]
    for bits in (8, 4):
        for label, group in (("whole layer", w.size), ("per row", COLS),
                             (f"per {GROUP}", GROUP)):
            q, scale = quantize(w, bits, group)
            stored = q
            if bits == 4:
                stored = pack_int4(q)
                q = unpack_int4(stored).reshape(q.shape)
            size = save(f"int{bits}_{label.replace(' ', '_')}", stored, scale)
            results.append((f"INT{bits}, scale {label}", size,
                            dequantize(q, scale, w.shape)))

    print(f"{'Method':<26}{'Size KB':>9}{'Smaller':>9}"
          f"{'Weight err':>12}{'Output err':>12}")
    for name, size, approx in results:
        weight_err = np.linalg.norm(approx - w) / np.linalg.norm(w)
        output_err = np.linalg.norm(run_layer(approx, x) - y) / np.linalg.norm(y)
        print(f"{name:<26}{size / 1024:>9.0f}{w.nbytes / size:>8.1f}x"
              f"{weight_err:>12.2%}{output_err:>12.2%}")


if __name__ == "__main__":
    main()
