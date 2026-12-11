import os
import cv2
import matplotlib.pyplot as plt
import numpy as np


def analyze_image_properties(img, name="Sample"):
  min_val = int(np.min(img))
  max_val = int(np.max(img))
  mean_val = float(np.mean(img))
  std_val = float(np.std(img))
  dynamic_range = max_val - min_val

  print(f"\n--- Image Analysis: {name} ---")
  print(f"Shape (H x W)  : {img.shape}")
  print(
      f"Intensity Range: [{min_val}, {max_val}] (Dynamic Range ="
      f" {dynamic_range})"
  )
  print(f"Mean Intensity : {mean_val:.2f}, Std Dev: {std_val:.2f}")

  cy, cx = img.shape[0] // 2, img.shape[1] // 2
  patch = img[cy - 1 : cy + 2, cx - 1 : cx + 2]
  center = int(patch[1, 1])
  n4 = [int(patch[0, 1]), int(patch[2, 1]), int(patch[1, 0]), int(patch[1, 2])]
  n8 = [int(v) for v in patch.flatten()]

  print(f"Center pixel at ({cy},{cx}) = {center}")
  print(f"4-Neighbors (N, S, W, E)  = {n4}")
  print(f"8-Neighbors (3x3 window)  = {n8}")


def hist_equalize_scratch(img):
  hist = np.bincount(img.flatten(), minlength=256)
  pdf = hist / float(img.size)
  cdf = np.cumsum(pdf)

  cdf_masked = np.ma.masked_equal(cdf, 0)
  cdf_normalized = (
      (cdf_masked - cdf_masked.min()) * 255 / (1.0 - cdf_masked.min())
  )
  lut = np.ma.filled(cdf_normalized, 0).round().astype(np.uint8)

  equalized = lut[img]
  return equalized, hist, lut


def convolve2d_scratch(img, kernel, padding_mode="reflect"):
  img_f = img.astype(np.float32)
  k = np.flipud(np.fliplr(kernel.astype(np.float32)))

  kh, kw = k.shape
  pad_h, pad_w = kh // 2, kw // 2
  H, W = img_f.shape

  padded = np.zeros((H + 2 * pad_h, W + 2 * pad_w), dtype=np.float32)
  padded[pad_h : pad_h + H, pad_w : pad_w + W] = img_f

  if padding_mode == "reflect":
    padded[:pad_h, pad_w : pad_w + W] = img_f[pad_h:0:-1, :]
    padded[pad_h + H :, pad_w : pad_w + W] = img_f[
        H - 2 : H - 2 - pad_h : -1, :
    ]
    padded[:, :pad_w] = padded[:, 2 * pad_w : pad_w : -1]
    padded[:, pad_w + W :] = padded[:, W - 2 : W - 2 - pad_w : -1]
  elif padding_mode == "zero":
    pass
  else:
    raise ValueError("padding_mode must be 'zero' or 'reflect'")

  output = np.zeros((H, W), dtype=np.float32)
  for i in range(kh):
    for j in range(kw):
      output += k[i, j] * padded[i : i + H, j : j + W]

  return np.clip(output, 0, 255).astype(np.uint8)


def run_verification():
  os.makedirs("RESULTS", exist_ok=True)
  syn_dir = os.path.join("DATA", "dev_synthetic_degraded")

  illum_files = sorted(
      [f for f in os.listdir(syn_dir) if f.endswith("_illum.png")]
  )
  gauss_files = sorted(
      [f for f in os.listdir(syn_dir) if f.endswith("_gaussian.png")]
  )

  if not illum_files or not gauss_files:
    print("Error: Degraded images not found. Run degradations.py first.")
    return

  img_illum = cv2.imread(
      os.path.join(syn_dir, illum_files[0]), cv2.IMREAD_GRAYSCALE
  )
  img_gauss = cv2.imread(
      os.path.join(syn_dir, gauss_files[0]), cv2.IMREAD_GRAYSCALE
  )

  analyze_image_properties(img_illum, name=illum_files[0])

  eq_scratch, _, _ = hist_equalize_scratch(img_illum)
  eq_opencv = cv2.equalizeHist(img_illum)
  diff_eq = np.abs(eq_scratch.astype(np.int16) - eq_opencv.astype(np.int16))
  print("\n--- Histogram Equalization Verification ---")
  print(
      f"Max absolute pixel difference (Scratch vs OpenCV): {np.max(diff_eq)}"
      f" (Mean diff: {np.mean(diff_eq):.4f})"
  )

  kernel_5x5 = np.ones((5, 5), dtype=np.float32) / 25.0
  conv_scratch = convolve2d_scratch(
      img_gauss, kernel_5x5, padding_mode="reflect"
  )
  conv_opencv = cv2.filter2D(
      img_gauss, -1, kernel_5x5, borderType=cv2.BORDER_REFLECT_101
  )
  diff_conv = np.abs(
      conv_scratch.astype(np.int16) - conv_opencv.astype(np.int16)
  )
  print("\n--- 5x5 Spatial Convolution Verification ---")
  print(
      f"Max absolute pixel difference (Scratch vs OpenCV): {np.max(diff_conv)}"
      f" (Mean diff: {np.mean(diff_conv):.4f})"
  )

  fig, axes = plt.subplots(2, 3, figsize=(14, 8))

  axes[0, 0].imshow(img_illum, cmap="gray")
  axes[0, 0].set_title("Uneven Illumination Input")
  axes[0, 0].axis("off")

  axes[0, 1].imshow(eq_scratch, cmap="gray")
  axes[0, 1].set_title("Hist Equalized (NumPy Scratch)")
  axes[0, 1].axis("off")

  axes[0, 2].imshow(eq_opencv, cmap="gray")
  axes[0, 2].set_title(
      f"Hist Equalized (OpenCV)\nMax Diff = {np.max(diff_eq)}"
  )
  axes[0, 2].axis("off")

  axes[1, 0].hist(img_illum.flatten(), bins=256, range=(0, 256), color="gray")
  axes[1, 0].set_title("Input Histogram")

  axes[1, 1].hist(eq_scratch.flatten(), bins=256, range=(0, 256), color="blue")
  axes[1, 1].set_title("Equalized Histogram")

  axes[1, 2].imshow(conv_scratch, cmap="gray")
  axes[1, 2].set_title(f"5x5 Conv Scratch (Max Diff={np.max(diff_conv)})")
  axes[1, 2].axis("off")

  plt.tight_layout()
  out_fig = os.path.join("RESULTS", "step2_scratch_verification.png")
  plt.savefig(out_fig, dpi=200)
  print(f"\nSaved verification figure to: {out_fig}")


if __name__ == "__main__":
  run_verification()
