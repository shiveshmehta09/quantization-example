import numpy as np
import os

# FP32 file
fp32_path = "files/parameters_fp32.bin"
weights_fp32 = np.fromfile(fp32_path, dtype=np.float32)
print("FP32 file content:")
print(weights_fp32)
print("FP32 dtype:", weights_fp32.dtype)
print("FP32 file size (bytes):", os.path.getsize(fp32_path))
print()

# FP16 file
fp16_path = "files/parameters_fp16.bin"
weights_fp16_read = np.fromfile(fp16_path, dtype=np.float16)
print("FP16 file content:")
print(weights_fp16_read)
print("FP16 dtype:", weights_fp16_read.dtype)
print("FP16 file size (bytes):", os.path.getsize(fp16_path))