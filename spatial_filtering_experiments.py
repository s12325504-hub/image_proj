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
  mu1_sq, mu2_sq, mu1_mu2 = mu1**2, mu2**2, mu1 * mu2
  sigma1_sq = cv2.GaussianBlur(i1**2, (11, 11), 1.5) - mu1_sq
  sigma2_sq = cv2.GaussianBlur(i2**2, (11, 11), 1.5) - mu2_sq
  sigma12 = cv2.GaussianBlur(i1 * i2, (11, 11), 1.5) - mu1_mu2
  ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
      (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
  )
  return float(np.mean(ssim_map))


def run_spatial_experiments():
  os.makedirs("RESULTS", exist_ok=True)
  clean_dir = os.path.join("DATA", "dev_clean")
  syn_dir = os.path.join("DATA", "dev_synthetic_degraded")

  clean_files = sorted(
      [f for f in os.listdir(clean_dir) if f.lower().endswith((".png", ".jpg"))]
  )[:8]
  print(
      f"Running spatial filter experiments on {len(clean_files)} dev images...",
      flush=True,
  )

  noise_types = {"Gaussian Noise": "_gaussian.png", "Salt & Pepper": "_sp.png"}
  kernel_sizes = [3, 5, 7]

  results = {
      nt: {
          "Noisy Input": [],
          **{
              f"{ftype} ({k}x{k})": []
              for ftype in ["Mean", "Median", "Gaussian"]
              for k in kernel_sizes
          },
      }
      for nt in noise_types
  }

  sample_vis = {}

  for idx, fname in enumerate(clean_files):
    base = os.path.splitext(fname)[0]
    clean_img = cv2.imread(
        os.path.join(clean_dir, fname), cv2.IMREAD_GRAYSCALE
    )

    for nt_label, suffix in noise_types.items():
      noisy_path = os.path.join(syn_dir, f"{base}{suffix}")
      if not os.path.exists(noisy_path):
        continue
      noisy_img = cv2.imread(noisy_path, cv2.IMREAD_GRAYSCALE)

      results[nt_label]["Noisy Input"].append(
          (compute_psnr(clean_img, noisy_img), compute_ssim(clean_img, noisy_img))
      )

      vis_dict = {"Noisy": noisy_img}
      for k in kernel_sizes:
        f_mean = cv2.blur(noisy_img, (k, k))
        f_med = cv2.medianBlur(noisy_img, k)
        f_gauss = cv2.GaussianBlur(noisy_img, (k, k), 0)

        results[nt_label][f"Mean ({k}x{k})"].append(
            (compute_psnr(clean_img, f_mean), compute_ssim(clean_img, f_mean))
        )
        results[nt_label][f"Median ({k}x{k})"].append(
            (compute_psnr(clean_img, f_med), compute_ssim(clean_img, f_med))
        )
        results[nt_label][f"Gaussian ({k}x{k})"].append(
            (compute_psnr(clean_img, f_gauss), compute_ssim(clean_img, f_gauss))
        )

        if idx == 0 and k == 3:
          vis_dict["Mean 3x3"] = f_mean
          vis_dict["Median 3x3"] = f_med
          vis_dict["Gauss 3x3"] = f_gauss

      if idx == 0:
        sample_vis[nt_label] = (clean_img, vis_dict)

  for nt_label, methods in results.items():
    print(
        f"\n=== Experiment 2: Spatial Filtering on {nt_label} ===", flush=True
    )
    print(f"{'Filter & Kernel':<20} | {'Avg PSNR (dB)':<15} | {'Avg SSIM':<10}")
    print("-" * 52)
    for m_name, vals in methods.items():
      avg_p = np.mean([v[0] for v in vals])
      avg_s = np.mean([v[1] for v in vals])
      print(f"{m_name:<20} | {avg_p:<15.2f} | {avg_s:<10.4f}")

  fig, axes = plt.subplots(2, 4, figsize=(16, 8))
  for row, (nt_label, (clean_img, vis_dict)) in enumerate(sample_vis.items()):
    show_keys = ["Noisy", "Mean 3x3", "Median 3x3", "Gauss 3x3"]
    for col, key in enumerate(show_keys):
      img_show = vis_dict[key]
      p_val = compute_psnr(clean_img, img_show)
      s_val = compute_ssim(clean_img, img_show)
      axes[row, col].imshow(img_show, cmap="gray")
      axes[row, col].set_title(
          f"{nt_label} - {key}\nPSNR: {p_val:.2f} | SSIM: {s_val:.4f}"
      )
      axes[row, col].axis("off")

  plt.tight_layout()
  out_fig = os.path.join("RESULTS", "step4_spatial_filtering.png")
  plt.savefig(out_fig, dpi=200)
  print(f"\nSaved spatial filtering figure to: {out_fig}", flush=True)


if __name__ == "__main__":
  run_spatial_experiments()