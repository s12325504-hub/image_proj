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


def step_denoise(img):
  med = cv2.medianBlur(img, 3)
  return cv2.GaussianBlur(med, (3, 3), 0.8)


def step_enhance_illum(img, gamma=0.65):
  norm = img.astype(np.float32) / 255.0
  corr = np.power(norm, gamma) * 255.0
  return np.clip(corr, 0, 255).astype(np.uint8)


def step_sharpen(img, amount=0.6):
  blurred = cv2.GaussianBlur(img, (3, 3), 1.0)
  sharpened = cv2.addWeighted(img, 1.0 + amount, blurred, -amount, 0)
  return np.clip(sharpened, 0, 255).astype(np.uint8)


def create_combined_degradation(clean_img):
  h, w = clean_img.shape
  x = np.linspace(1.0, 0.5, w)
  y = np.linspace(1.0, 0.65, h)
  xv, yv = np.meshgrid(x, y)
  illum_mask = xv * yv
  degraded = clean_img.astype(np.float32) * illum_mask
  noise = np.random.normal(0, 12, clean_img.shape)
  degraded = np.clip(degraded + noise, 0, 255).astype(np.uint8)
  num_sp = int(0.01 * clean_img.size)
  coords_y = np.random.randint(0, h, num_sp)
  coords_x = np.random.randint(0, w, num_sp)
  degraded[coords_y[: num_sp // 2], coords_x[: num_sp // 2]] = 255
  degraded[coords_y[num_sp // 2 :], coords_x[num_sp // 2 :]] = 0
  return degraded


def run_order_experiments():
  np.random.seed(42)
  os.makedirs("RESULTS", exist_ok=True)
  clean_dir = os.path.join("DATA", "dev_clean")
  clean_files = sorted(
      [f for f in os.listdir(clean_dir) if f.lower().endswith((".png", ".jpg"))]
  )[:10]

  print(
      f"Testing 3 processing orders on {len(clean_files)} combined-degraded"
      " images...",
      flush=True,
  )

  orders = {
      "Combined Degraded Input": [],
      "Order A: Denoise -> Illum -> Sharpen": [],
      "Order B: Illum -> Denoise -> Sharpen": [],
      "Order C: Sharpen -> Denoise -> Illum": [],
  }

  sample_vis = None

  for idx, fname in enumerate(clean_files):
    clean_img = cv2.imread(
        os.path.join(clean_dir, fname), cv2.IMREAD_GRAYSCALE
    )
    deg_img = create_combined_degradation(clean_img)

    res_a = step_sharpen(step_enhance_illum(step_denoise(deg_img)))
    res_b = step_sharpen(step_denoise(step_enhance_illum(deg_img)))
    res_c = step_enhance_illum(step_denoise(step_sharpen(deg_img)))

    outputs = {
        "Combined Degraded Input": deg_img,
        "Order A: Denoise -> Illum -> Sharpen": res_a,
        "Order B: Illum -> Denoise -> Sharpen": res_b,
        "Order C: Sharpen -> Denoise -> Illum": res_c,
    }

    for name, out_img in outputs.items():
      orders[name].append(
          (compute_psnr(clean_img, out_img), compute_ssim(clean_img, out_img))
      )

    if idx == 0:
      sample_vis = (clean_img, outputs)

  print(
      "\n=== Experiment 4: Processing Order Comparison (Dev Set) ===",
      flush=True,
  )
  print(f"{'Pipeline Order':<38} | {'Avg PSNR (dB)':<14} | {'Avg SSIM':<10}")
  print("-" * 68)
  for name, vals in orders.items():
    avg_p = np.mean([v[0] for v in vals])
    avg_s = np.mean([v[1] for v in vals])
    print(f"{name:<38} | {avg_p:<14.2f} | {avg_s:<10.4f}")

  if sample_vis:
    clean_img, outputs = sample_vis
    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    axes[0].imshow(clean_img, cmap="gray")
    axes[0].set_title("Ground Truth")
    axes[0].axis("off")

    for i, (name, img_out) in enumerate(outputs.items(), start=1):
      p_val = compute_psnr(clean_img, img_out)
      s_val = compute_ssim(clean_img, img_out)
      short_title = name.split(":")[0]
      axes[i].imshow(img_out, cmap="gray")
      axes[i].set_title(f"{short_title}\nPSNR:{p_val:.2f} | SSIM:{s_val:.4f}")
      axes[i].axis("off")

    plt.tight_layout()
    out_fig = os.path.join("RESULTS", "step6_pipeline_orders.png")
    plt.savefig(out_fig, dpi=200)
    print(f"\nSaved pipeline order figure to: {out_fig}", flush=True)


if __name__ == "__main__":
  run_order_experiments()