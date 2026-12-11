import os
import cv2
import matplotlib.pyplot as plt
import numpy as np


def compute_psnr(img1, img2):
  mse = np.mean((img1.astype(np.float32) - img2.astype(np.float32)) ** 2)
  if mse == 0:
    return float("inf")
  return 20.0 * np.log10(255.0 / np.sqrt(mse))


def compute_ssim(img1, img2):
  C1 = (0.01 * 255) ** 2
  C2 = (0.03 * 255) ** 2
  i1 = img1.astype(np.float32)
  i2 = img2.astype(np.float32)

  mu1 = cv2.GaussianBlur(i1, (11, 11), 1.5)
  mu2 = cv2.GaussianBlur(i2, (11, 11), 1.5)

  mu1_sq = mu1**2
  mu2_sq = mu2**2
  mu1_mu2 = mu1 * mu2

  sigma1_sq = cv2.GaussianBlur(i1**2, (11, 11), 1.5) - mu1_sq
  sigma2_sq = cv2.GaussianBlur(i2**2, (11, 11), 1.5) - mu2_sq
  sigma12 = cv2.GaussianBlur(i1 * i2, (11, 11), 1.5) - mu1_mu2

  ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
      (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
  )
  return float(np.mean(ssim_map))


def contrast_stretching(img):
  p2, p98 = np.percentile(img, (2, 98))
  return np.clip((img.astype(np.float32) - p2) * 255.0 / (p98 - p2), 0, 255).astype(
      np.uint8
  )


def gamma_correction(img, gamma=0.6):
  return np.clip(
      np.power(img.astype(np.float32) / 255.0, gamma) * 255.0, 0, 255
  ).astype(np.uint8)


def apply_clahe(img, clip_limit=2.0, grid_size=(8, 8)):
  return cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size).apply(
      img
  )


def run_intensity_experiments():
  os.makedirs("RESULTS", exist_ok=True)
  clean_dir = os.path.join("DATA", "dev_clean")
  syn_dir = os.path.join("DATA", "dev_synthetic_degraded")

  if not os.path.exists(clean_dir):
    print(f"ERROR: Folder not found -> {os.path.abspath(clean_dir)}", flush=True)
    return

  clean_files = sorted(
      [f for f in os.listdir(clean_dir) if f.lower().endswith((".png", ".jpg"))]
  )
  print(f"Processing {len(clean_files)} images...", flush=True)

  metrics = {
      "Degraded (Illum)": [],
      "Contrast Stretch": [],
      "Gamma (0.6)": [],
      "Global Hist Eq": [],
      "CLAHE (Adaptive)": [],
  }
  sample_results = None

  for idx, fname in enumerate(clean_files):
    base = os.path.splitext(fname)[0]
    clean_path = os.path.join(clean_dir, fname)
    illum_path = os.path.join(syn_dir, f"{base}_illum.png")

    if not os.path.exists(illum_path):
      continue

    clean_img = cv2.imread(clean_path, cv2.IMREAD_GRAYSCALE)
    illum_img = cv2.imread(illum_path, cv2.IMREAD_GRAYSCALE)

    outputs = {
        "Degraded (Illum)": illum_img,
        "Contrast Stretch": contrast_stretching(illum_img),
        "Gamma (0.6)": gamma_correction(illum_img, gamma=0.6),
        "Global Hist Eq": cv2.equalizeHist(illum_img),
        "CLAHE (Adaptive)": apply_clahe(illum_img, 2.0, (8, 8)),
    }

    for method, out_img in outputs.items():
      metrics[method].append(
          (compute_psnr(clean_img, out_img), compute_ssim(clean_img, out_img))
      )

    if idx == 0:
      sample_results = (clean_img, outputs)

  print(
      "\n=== Experiment 1: Intensity Transformations (Dev Set Average) ===",
      flush=True,
  )
  print(f"{'Method':<22} | {'Avg PSNR (dB)':<15} | {'Avg SSIM':<10}")
  print("-" * 55)
  for method, vals in metrics.items():
    avg_p = np.mean([v[0] for v in vals])
    avg_s = np.mean([v[1] for v in vals])
    print(f"{method:<22} | {avg_p:<15.2f} | {avg_s:<10.4f}")

  if sample_results:
    clean_img, outputs = sample_results
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    axes[0].imshow(clean_img, cmap="gray")
    axes[0].set_title("Ground Truth (Clean)")
    axes[0].axis("off")

    for i, (method, img_out) in enumerate(outputs.items(), start=1):
      p_val = compute_psnr(clean_img, img_out)
      s_val = compute_ssim(clean_img, img_out)
      axes[i].imshow(img_out, cmap="gray")
      axes[i].set_title(f"{method}\nPSNR: {p_val:.2f} dB | SSIM: {s_val:.4f}")
      axes[i].axis("off")

    plt.tight_layout()
    out_fig = os.path.join("RESULTS", "step3_intensity_comparison.png")
    plt.savefig(out_fig, dpi=200)
    print(f"\nSaved comparison figure to: {out_fig}", flush=True)


if __name__ == "__main__":
  run_intensity_experiments()