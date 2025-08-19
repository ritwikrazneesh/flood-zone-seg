import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from augmentations import SpeckleAugmentation
from decompositions import pauli_decomposition

class SARDataset(Dataset):
    """Dataset for labeled SAR data (placeholder; replace with real loader)."""
    def __init__(self, data_paths, label_paths, transform=None):
        self.data_paths = data_paths  # List of paths to PolSAR files (HH, HV, VH, VV)
        self.label_paths = label_paths  # Binary masks (flood=1, no-flood=0)
        self.transform = transform

    def __len__(self):
        return len(self.data_paths)

    def __getitem__(self, idx):
        # Placeholder loading (assume data is loaded as tensors)
        hh, hv, vh, vv = torch.rand(256, 256), torch.rand(256, 256), torch.rand(256, 256), torch.rand(256, 256)  # Replace with actual load
        img = pauli_decomposition(hh, hv, vh, vv)  # Decompose to 3 channels
        label = torch.rand(256, 256).round()  # Placeholder binary label
        
        if self.transform:
            img = self.transform(img)
        
        return img, label

class UnlabeledSARDataset(Dataset):
    """For unlabeled data in semi-supervised learning."""
    def __init__(self, data_paths, transform=None):
        self.data_paths = data_paths
        self.transform = transform

    def __len__(self):
        return len(self.data_paths)

    def __getitem__(self, idx):
        hh, hv, vh, vv = torch.rand(256, 256), torch.rand(256, 256), torch.rand(256, 256), torch.rand(256, 256)  # Placeholder
        img = pauli_decomposition(hh, hv, vh, vv)
        if self.transform:
            img = self.transform(img)
        return img

# Example transforms
transform = transforms.Compose([SpeckleAugmentation(), transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)])

# Loaders (example)
# labeled_loader = DataLoader(SARDataset(labeled_paths, label_paths, transform), batch_size=16)
# unlabeled_loader = DataLoader(UnlabeledSARDataset(unlabeled_paths, transform), batch_size=16)