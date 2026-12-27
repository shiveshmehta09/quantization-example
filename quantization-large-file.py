import numpy as np
import os

input_path = "files/parameters_fp32.bin"
output_path = "files/parameters_fp16.bin"

chunk_size = 1_000_000  # number of float32 values per chunk (~4 MB)

with open(input_path, "rb") as f_in, open(output_path, "wb") as f_out:
    while True:
        # Read a chunk of float32
        data = np.fromfile(f_in, dtype=np.float32, count=chunk_size)
        if data.size == 0:
            break

        # Convert to float16
        data_fp16 = data.astype(np.float16)

        # Write to output file
        data_fp16.tofile(f_out)