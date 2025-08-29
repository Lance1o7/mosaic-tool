from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from mosaic import ToPackedRGGB, make_previews

transform = transforms.Compose([transforms.ToTensor(), ToPackedRGGB(linearize=True, return_orig=True)])
dataset = datasets.CIFAR10(root="./data", train=False, transform=transform, download=True)
classes = ("plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
n_images = 10
fig, axes = plt.subplots(n_images, 3, figsize=(9, 30))

for i in range(n_images):
    (packed, orig_srgb), label = dataset[i]
    orig, recon_cv2, recon_simp = make_previews(packed, orig_srgb)

    axes[i, 0].imshow(orig)
    axes[i, 0].set_title(f"Original Image: {classes[label]} Before Mosaic")
    axes[i, 0].axis("off")

    axes[i, 1].imshow(recon_cv2)
    axes[i, 1].set_title("OpenCV Demosaic")
    axes[i, 1].axis("off")

    axes[i, 2].imshow(recon_simp)
    axes[i, 2].set_title("Simple Demosaic")
    axes[i, 2].axis("off")

plt.tight_layout()
plt.savefig("preview.png", dpi=300, bbox_inches="tight")
print("Saved")