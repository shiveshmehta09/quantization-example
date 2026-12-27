# Quantization Example

Small NumPy scripts that show how to shrink AI model weights by storing each number in fewer bits, and how much accuracy that costs.

## Setup

Requires Python 3.9 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Run the scripts from the project folder, because they use relative paths.

```bash
python quantization.py    # convert the FP32 sample to FP16
python explanation.py     # print both files to compare them
python experiments.py     # compare FP16, INT8 and INT4
```

| File | Purpose |
|---|---|
| `quantization.py` | Converts the whole FP32 file to FP16 at once |
| `quantization-large-file.py` | Does the same in chunks, for files too big for memory |
| `explanation.py` | Prints the values, data types and sizes of both files |
| `experiments.py` | Compares seven ways to shrink a 1024 x 1024 layer |
| `files/parameters_fp32.bin` | Original sample weights (input) |
| `files/parameters_fp16.bin` | Converted weights (output, can be regenerated) |

## Experiment results

| Method | Size (KB) | Smaller | Output error |
|---|---:|---:|---:|
| FP32 (original) | 4096 | 1.0x | 0.00% |
| FP16 | 2048 | 2.0x | 0.02% |
| INT8, one scale for the whole layer | 1024 | 4.0x | 7.35% |
| INT8, one scale per row | 1028 | 4.0x | 0.83% |
| INT8, one scale per 32 weights | 1152 | 3.6x | 0.54% |
| INT4, one scale for the whole layer | 512 | 8.0x | 90.16% |
| INT4, one scale per row | 516 | 7.9x | 14.79% |
| INT4, one scale per 32 weights | 640 | 6.4x | 9.73% |

Output error is how far the layer's results drift from the FP32 original.

INT8 and INT4 divide weights by a scale and round them to whole numbers. The largest weight in a group sets its scale, so one unusually large weight can ruin the precision of every weight sharing it. Smaller groups limit that damage but need more space for scales.

The weights are randomly generated with one deliberate outlier, so these percentages will not match a real model.

To experiment, change `OUTLIER` or `GROUP` at the top of `experiments.py`. `GROUP` must divide evenly into `COLS`.
