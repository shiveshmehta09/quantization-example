import numpy as np

weights_fp32 = np.fromfile("files/parameters_fp32.bin", dtype=np.float32)
weights_fp16 = weights_fp32.astype(np.float16)

weights_fp16.tofile("files/parameters_fp16.bin")