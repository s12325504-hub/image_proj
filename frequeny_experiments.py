
import os
import time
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
  mu1_sq, mu2_sq, mu1_mu2 = mu1**2, mu2**2, mu1 * mu2
  sigma1_sq = cv2.GaussianBlur(i1**2, (11, 11), 1.5) - mu1_sq
  sigma2_sq = cv2.GaussianBlur(i2**2, (11, 11), 1.5) - mu2_sq
  sigma12 = cv2.GaussianBlur(i1 * i2, (11, 11), 1.5) - mu1_mu2
  ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
      (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
  )
  return float(np.mean(ssim_map))


def frequency_filter(img, filter_type="ideal_lp", cutoff=40):
  f = np.fft.fft2(img.astype(np.float32))
  fshift = np.fft.fftshift(f)
  magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1)

  rows, cols = img.shape
  crow, ccol = rows // 2, cols // 2
  y, x = np.ogrid[:rows, :cols]
  dist = np.sqrt((x - ccol) ** 2 + (y - crow) ** 2)

  if filter_type == "ideal_lp":
    mask = (dist <= cutoff).astype(np.float32)
  elif filter_type == "gaussian_lp":
    mask = np.exp(-(dist**2) / (2 * (cutoff**2))).astype(np.float32)
  elif filter_type == "ideal_hp":
    mask = (dist > cutoff).astype(np.float32)
  elif filter_type == "gaussian_hp":
    mask = (1.0 - np.exp(-(dist**2) / (2 * (cutoff**2)))).astype(np.float32)
  else:
    raise ValueError("Unknown filter type")

  fshift_filtered = fshift * mask
  img_back = np.abs(np.fft.ifft2(np.fft.ifftshift(fshift_filtered)))
  img_back = np.clip(img_back, 0, 255).astype(np.uint8)
  return img_back, magnitude_spectrum


def run_frequency_experiments():
  os.makedirs("RESULTS", exist_ok=True)
  clean_dir = os.path.join("DATA", "dev_clean")
  syn_dir = os.path.join("DATA", "dev_synthetic_degraded")

  clean_files = sorted(
      [f for f in os.listdir(clean_dir) if f.lower().endswith((".png", ".jpg"))]
  )[:8]
  print(
      f"Running frequency-domain experiments on {len(clean_files)} dev"
      " images...",
      flush=True,
  )

  cutoffs = [25, 45, 70]
  methods = [
      "Spatial Gaussian (3x3)",
      "Ideal LP (D0=25)",
      "Ideal LP (D0=45)",
      "Ideal LP (D0=70)",
      "Gaussian LP (D0=25)",
      "Gaussian LP (D0=45)",
      "Gaussian LP (D0=70)",
  ]

  stats = {m: {"psnr": [], "ssim": [], "time": []} for m in methods}
  sample_data = None

  for idx, fname in enumerate(clean_files):
    base = os.path.splitext(fname)[0]
    clean_img = cv2.imread(
        os.path.join(clean_dir, fname), cv2.IMREAD_GRAYSCALE
    )
    noisy_path = os.path.join(syn_dir, f"{base}_gaussian.png")
    if not os.path.exists(noisy_path):
      continue
    noisy_img = cv2.imread(noisy_path, cv2.IMREAD_GRAYSCALE)

    t0 = time.perf_counter()
    sp_gauss = cv2.GaussianBlur(noisy_img, (3, 3), 0)
    t_sp = (time.perf_counter() - t0) * 1000.0
    stats["Spatial Gaussian (3x3)"]["psnr"].append(
        compute_psnr(clean_img, sp_gauss)
    )
    stats["Spatial Gaussian (3x3)"]["ssim"].append(
        compute_ssim(clean_img, sp_gauss)
    )
    stats["Spatial Gaussian (3x3)"]["time"].append(t_sp)

    for d0 in cutoffs:
      t0 = time.perf_counter()
      ilp, spec = frequency_filter(noisy_img, "ideal_lp", d0)
      t_ilp = (time.perf_counter() - t0) * 1000.0
      stats[f"Ideal LP (D0={d0})"]["psnr"].append(compute_psnr(clean_img, ilp))
      stats[f"Ideal LP (D0={d0})"]["ssim"].append(compute_ssim(clean_img, ilp))
      stats[f"Ideal LP (D0={d0})"]["time"].append(t_ilp)

      t0 = time.perf_counter()
      glp, _ = frequency_filter(noisy_img, "gaussian_lp", d0)
      t_glp = (time.perf_counter() - t0) * 1000.0
      stats[f"Gaussian LP (D0={d0})"]["psnr"].append(
          compute_psnr(clean_img, glp)
      )
      stats[f"Gaussian LP (D0={d0})"]["ssim"].append(
          compute_ssim(clean_img, glp)
      )
      stats[f"Gaussian LP (D0={d0})"]["time"].append(t_glp)

    if idx == 0:
      ilp_25, spec = frequency_filter(noisy_img, "ideal_lp", 25)
      glp_45, _ = frequency_filter(noisy_img, "gaussian_lp", 45)
      ghp_30, _ = frequency_filter(noisy_img, "gaussian_hp", 30)
      sample_data = (clean_img, noisy_img, spec, ilp_25, glp_45, ghp_30)

  print(
      "\n=== Experiment 3: Spatial vs Frequency-Domain Smoothing ===",
      flush=True,
  )
  print(
      f"{'Method':<24} | {'PSNR (dB)':<10} | {'SSIM':<8} | {'Time (ms)':<10}"
  )
  print("-" * 62)
  for m in methods:
    p = np.mean(stats[m]["psnr"])
    s = np.mean(stats[m]["ssim"])
    t = np.mean(stats[m]["time"])
    print(f"{m:<24} | {p:<10.2f} | {s:<8.4f} | {t:<10.3f}")

  if sample_data:
    clean_img, noisy_img, spec, ilp_25, glp_45, ghp_30 = sample_data
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    axes[0, 0].imshow(noisy_img, cmap="gray")
    axes[0, 0].set_title("Noisy Input")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(spec, cmap="gray")
    axes[0, 1].set_title("Centered Magnitude Spectrum")
    axes[0, 1].axis("off")

    axes[0, 2].imshow(ilp_25, cmap="gray")
    axes[0, 2].set_title("Ideal Low-Pass (D0=25)\nNotice Ringing Artifacts")
    axes[0, 2].axis("off")

    axes[1, 0].imshow(glp_45, cmap="gray")
    axes[1, 0].set_title("Gaussian Low-Pass (D0=45)\nSmooth without Ringing")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(ghp_30, cmap="gray")
    axes[1, 1].set_title("Gaussian High-Pass (D0=30)\nEdge Extraction")
    axes[1, 1].axis("off")

    axes[1, 2].imshow(clean_img, cmap="gray")
    axes[1, 2].set_title("Ground Truth (Clean)")
    axes[1, 2].axis("off")

    plt.tight_layout()
    out_fig = os.path.join("RESULTS", "step5_frequency_domain.png")
    plt.savefig(out_fig, dpi=200)
    print(f"\nSaved frequency-domain figure to: {out_fig}", flush=True)


if __name__ == "__main__":
  run_frequency_experiments()