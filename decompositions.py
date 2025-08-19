import numpy as np
import torch

def pauli_decomposition(hh, hv, vh, vv):
    """Pauli decomposition for PolSAR data.
    Inputs: hh, hv, vh, vv (torch tensors or np arrays, shape (H, W)).
    Outputs: 3-channel tensor: |HH+VV|^2/2, |HH-VV|^2/2, 2|HV|^2.
    """
    if isinstance(hh, torch.Tensor):
        abs_sq = torch.abs
    else:
        abs_sq = np.abs
    
    t11 = abs_sq(hh + vv) ** 2 / 2
    t22 = abs_sq(hh - vv) ** 2 / 2
    t33 = 2 * abs_sq(hv) ** 2  # Assuming HV = VH for reciprocity
    return torch.stack([t11, t22, t33], dim=0) if isinstance(hh, torch.Tensor) else np.stack([t11, t22, t33])

# Other decompositions (e.g., H/A/Alpha) can be added here if needed.