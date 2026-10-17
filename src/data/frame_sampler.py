"""Uniform chronological sampling, including safe repetition for short videos."""
import numpy as np


def uniform_indices(num_frames, sequence_length=16):
    if num_frames < 1 or sequence_length < 1:
        raise ValueError('At least one readable frame and a positive sequence length are required')
    return np.linspace(0, num_frames - 1, sequence_length).astype(np.int64)
