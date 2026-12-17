import os
import cv2
import matplotlib.pyplot as plt

syn_dir = os.path.join("DATA", "final_test_synthetic_degraded")
real_dir = os.path.join("DATA", "final_test_real_degraded")
prefix = "2"
real_name = sorted(os.listdir(real_dir))[0]

imgs = [
    ("Clean Ground Truth", os.path.join(syn_dir, f"{prefix}_clean.png")),
    ("Gaussian Noise", os.path.join(syn_dir, f"{prefix}_gaussian.png")),
    ("Salt & Pepper", os.path.join(syn_dir, f"{prefix}_sp.png")),
    ("Uneven Illumination", os.path.join(syn_dir, f"{prefix}_illum.png")),
    ("Gaussian Blur", os.path.join(syn_dir, f"{prefix}_blur.png")),
    ("Real Degraded", os.path.join(real_dir, real_name)),
]

fig, axes = plt.subplots(2, 3, figsize=(12, 7))
for ax, (title, path) in zip(axes.flat, imgs):
  img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
  ax.imshow(img, cmap="gray")
  ax.set_title(title)
  ax.axis("off")

plt.tight_layout()
os.makedirs("RESULTS", exist_ok=True)
plt.savefig(os.path.join("RESULTS", "fig2_dataset_samples.png"), dpi=200)
print("Saved: RESULTS/fig2_dataset_samples.png")
