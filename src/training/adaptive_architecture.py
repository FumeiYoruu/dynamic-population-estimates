"""Adaptive model architecture scaling based on input dimension size."""

from typing import List
import math


def compute_adaptive_hidden_dims(
    input_dim: int,
    start_multiplier: float = 2.0,
    min_layer_size: int = 64,
    max_layer_size: int = 2048,
    max_layers: int = 4,
    reduction_factor: float = 0.64
) -> List[int]:
    if input_dim <= 0:
        raise ValueError(f"input_dim must be positive, got {input_dim}")

    first_hidden = round(int(start_multiplier * input_dim) / 16) * 16
    first_hidden = max(first_hidden, min_layer_size)
    first_hidden = min(first_hidden, max_layer_size)

    hidden_dims = [first_hidden]
    current_size = first_hidden
    for _ in range(max_layers - 1):
        next_size = round(int(current_size * reduction_factor) / 16) * 16
        if next_size < min_layer_size:
            if hidden_dims[-1] != min_layer_size:
                hidden_dims.append(min_layer_size)
            break
        hidden_dims.append(next_size)
        current_size = next_size

    return hidden_dims


def get_architecture_summary(input_dim: int, hidden_dims: List[int], output_dim: int) -> str:
    layers = [input_dim] + hidden_dims + [output_dim]
    layer_str = " -> ".join(str(dim) for dim in layers)
    total_params = sum(layers[i] * layers[i+1] + layers[i+1] for i in range(len(layers) - 1))
    params_str = f"{total_params:,}" if total_params < 1e6 else f"{total_params/1e6:.2f}M"
    return f"{layer_str}  (~{params_str} params)"

