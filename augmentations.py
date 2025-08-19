import torch
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.util import random_noise

class SpeckleAugmentation:
    """Augmentation to simulate/reduce speckle noise in SAR data."""
    def __init__(self, prob=0.5):
        self.prob = prob

    def __call__(self, img):
        if np.random.rand() < self.prob:
            # Add multiplicative Gamma noise (common for speckle)
            img = torch.from_numpy(random_noise(img.numpy(), mode='speckle', var=0.1)).float()
        
        if np.random.rand() < self.prob:
            # Apply Lee filter for speckle reduction (simple Gaussian approx)
            img_np = img.numpy()
            for c in range(img_np.shape[0]):
                img_np[c] = gaussian_filter(img_np[c], sigma=1.0)
            img = torch.from_numpy(img_np).float()
        
        return img

# Usage: aug = SpeckleAugmentation(); augmented_img = aug(img)