# BitsAndBytes

vLLM now supports [BitsAndBytes](https://github.com/TimDettmers/bitsandbytes) for more efficient model inference.
BitsAndBytes quantizes models to reduce memory usage without significantly sacrificing accuracy.
Compared to other quantization methods, BitsAndBytes eliminates the need for calibrating the quantized model with input data.

Below are the steps to utilize BitsAndBytes with vLLM.

```bash
pip install bitsandbytes>=0.49.2
```

vLLM reads the model's config file and supports both in-flight quantization and pre-quantized checkpoint.

You can find bitsandbytes quantized models on [Hugging Face](https://huggingface.co/models?search=bitsandbytes).
And usually, these repositories have a config.json file that includes a quantization_config section.

## Read quantized checkpoint

For pre-quantized checkpoints, vLLM will try to infer the quantization method from the config file, so you don't need to explicitly specify the quantization argument.

```python
from vllm import LLM
import torch
# unsloth/tinyllama-bnb-4bit is a pre-quantized checkpoint.
model_id = "unsloth/tinyllama-bnb-4bit"
llm = LLM(
    model=model_id,
    dtype=torch.bfloat16,
    trust_remote_code=True,
)
```

## Inflight quantization: load as 4bit quantization

For inflight 4bit quantization with BitsAndBytes, you need to explicitly specify the quantization argument.

```python
from vllm import LLM
import torch
model_id = "huggyllama/llama-7b"
llm = LLM(
    model=model_id,
    dtype=torch.bfloat16,
    trust_remote_code=True,
    quantization="bitsandbytes",
)
```

## OpenAI Compatible Server

Append the following to your model arguments for 4bit inflight quantization:

```bash
--quantization bitsandbytes
```

## Performance considerations

BitsAndBytes is **weight-only** quantization: weights are stored in 4-bit/8-bit to save
GPU memory, but they are dequantized to FP16/BF16 before each matmul, which still runs in
half precision. This primarily trades latency for a smaller memory footprint.

!!! warning
    At **small batch sizes** (e.g. single-request, latency-sensitive serving) the linear
    layers are memory-bandwidth-bound, and the extra dequantization / mixed-precision path
    is not amortized by compute. End-to-end latency can therefore be **significantly worse**
    than the unquantized FP16/BF16 model. For example, [#43700](https://github.com/vllm-project/vllm/issues/43700)
    reports a ~4x latency regression for bitsandbytes 8-bit at `batch=1` on an NVIDIA L4.
    The overhead amortizes as batch size grows, so the regression shrinks at larger batches.

Practical guidance:

- Use BitsAndBytes when you are **memory-capacity constrained** (e.g. fitting a larger
  model on a given GPU), not to speed up low-latency serving.
- For latency-sensitive or high-throughput serving, prefer a hardware-accelerated
  low-precision format such as [FP8](fp8.md) (Hopper/Ada/Blackwell), INT8 [W8A8](int8.md),
  or INT4 [W4A16](int4.md) via LLM Compressor — or run the model unquantized.
