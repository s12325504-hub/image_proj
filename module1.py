import os
import cv2
import matplotlib.pyplot as plt

syn_dir = os.path.join("DATA", "final_test_synthetic_degraded")
clean_img = cv2.imread(os.path.join(syn_dir, "2_clean.png"), cv2.IMREAD_GRAYSCALE)
deg_img = cv2.imread(os.path.join(syn_dir, "2_illum.png"), cv2.IMREAD_GRAYSCALE)

fig, axes = plt.subplots(2, 2, figsize=(11, 7))

# الصف الأول: الصور
axes[0, 0].imshow(clean_img, cmap="gray")
axes[0, 0].set_title("Clean Document")
axes[0, 0].axis("off")

axes[0, 1].imshow(deg_img, cmap="gray")
axes[0, 1].set_title("Degraded (Uneven Illumination)")
axes[0, 1].axis("off")

# الصف الثاني: الهستوغرام
axes[1, 0].hist(clean_img.ravel(), bins=256, range=(0, 255), color="#1E3A5F")
axes[1, 0].set_title("Clean Histogram (Bimodal Peak)")
axes[1, 0].set_xlabel("Pixel Intensity (0-255)")
axes[1, 0].set_ylabel("Pixel Count")

axes[1, 1].hist(deg_img.ravel(), bins=256, range=(0, 255), color="#B91C1C")
axes[1, 1].set_title("Degraded Histogram (Spread / Shifted)")
axes[1, 1].set_xlabel("Pixel Intensity (0-255)")
axes[1, 1].set_ylabel("Pixel Count")

plt.tight_layout()
os.makedirs("RESULTS", exist_ok=True)
out_path = os.path.join("RESULTS", "step1_exploration.png")
plt.savefig(out_path, dpi=200)
print(f"Saved: {out_path}")
