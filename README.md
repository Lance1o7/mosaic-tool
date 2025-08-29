# Mosaic / Demosaic Tool

Simulates camera sensor pipeline by converting CIFAR-10 images to raw RGGB Bayer pattern format and reconstructing them back to RGB.

![preview](./preview.png)

## Dependency
```bash
pip install torch torchvision opencv-python matplotlib numpy
```

## Basic Usage
```python
from torchvision import datasets, transforms
from mosaic import ToPackedRGGB, make_previews

# Load CIFAR-10 with mosaic transform
transform = transforms.Compose([
    transforms.ToTensor(),
    ToPackedRGGB(linearize=True, return_orig=True)
])
dataset = datasets.CIFAR10(root="./data", train=False, 
                           transform=transform, download=True)

# Get packed raw data
(packed, orig_srgb), label = dataset[0]  # packed: [4,16,16]
```

## Demo
```
python example.py
```