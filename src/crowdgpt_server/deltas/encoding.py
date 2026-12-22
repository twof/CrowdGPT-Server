"""The number formats a dense delta can arrive in. It is stored as bf16."""
import torch

BYTES_PER_PARAM = {"bf16": 2, "fp16": 2, "fp8": 1, "fp32": 4}


def decode(buf: bytearray, fmt: str) -> torch.Tensor:
    if fmt == "fp8": return torch.frombuffer(buf, dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.float32)
    if fmt == "fp16": return torch.frombuffer(buf, dtype=torch.uint16).view(torch.float16).to(torch.float32)
    if fmt == "fp32": return torch.frombuffer(buf, dtype=torch.float32)
    return torch.frombuffer(buf, dtype=torch.uint16).view(torch.bfloat16).to(torch.float32)


def encode_bf16(t: torch.Tensor) -> bytes:
    return t.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()
