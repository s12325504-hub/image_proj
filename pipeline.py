
import argparse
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


def run_document_pipeline(
    img, median_k=3, gauss_k=3, gamma=0.65, sharpen_amount=0.6
):
  stages = {}
  stages["0_input"] = img

  step1 = cv2.medianBlur(img, median_k)
  step1 = cv2.GaussianBlur(step1, (gauss_k, gauss_k), 0.8)
  stages["1_denoised"] = step1

  norm = step1.astype(np.float32) / 255.0
  step2 = np.clip(np.power(norm, gamma) * 255.0, 0, 255).astype(np.uint8)
  stages["2_illum_corrected"] = step2

  blurred = cv2.GaussianBlur(step2, (3, 3), 1.0)
  step3 = cv2.addWeighted(
      step2, 1.0 + sharpen_amount, blurred, -sharpen_amount, 0
  )
  step3 = np.clip(step3, 0, 255).astype(np.uint8)
  stages["3_final_restored"] = step3

  return step3, stages


def process_single_image(args):
  img = cv2.imread(args.input, cv2.IMREAD_GRAYSCALE)
  if img is None:
    print(f"Error: Cannot read image at {args.input}", flush=True)
    return

  os.makedirs(args.output_dir, exist_ok=True)
  base = os.path.splitext(os.path.basename(args.input))[0]

  t0 = time.perf_counter()
  final_img, stages = run_document_pipeline(
      img,
      median_k=args.median_k,
      gauss_k=args.gauss_k,
      gamma=args.gamma,
      sharpen_amount=args.sharpen,
  )
  elapsed_ms = (time.perf_counter() - t0) * 1000.0

  for stage_name, stage_img in stages.items():
    out_path = os.path.join(args.output_dir, f"{base}_{stage_name}.png")
    cv2.imwrite(out_path, stage_img)

  print(
      f"Processed '{args.input}' in {elapsed_ms:.2f} ms -> Saved all stages to"
      f" '{args.output_dir}'",
      flush=True,
  )


def evaluate_held_out_test(args):
  os.makedirs(os.path.join("RESULTS", "final_test_outputs"), exist_ok=True)
  clean_dir = os.path.join("DATA", "final_test_clean")
  syn_dir = os.path.join("DATA", "final_test_synthetic_degraded")
  real_dir = os.path.join("DATA", "final_test_real_degraded")

  degradation_types = {
      "Gaussian Noise": "_gaussian.png",
      "Salt & Pepper": "_sp.png",
      "Uneven Illumination": "_illum.png",
      "Blur": "_blur.png",
  }

  clean_files = sorted(
      [f for f in os.listdir(clean_dir) if f.lower().endswith((".png", ".jpg"))]
  )

  print(
      "\n=== Experiment 5: Frozen Pipeline Evaluation on Held-Out Test Set ===",
      flush=True,
  )
  print(
      f"{'Degradation Type':<22} | {'In PSNR':<9} | {'Out PSNR':<9} |"
      f" {'In SSIM':<9} | {'Out SSIM':<9} | {'Time (ms)':<10}"
  )
  print("-" * 82)

  for deg_label, suffix in degradation_types.items():
    in_psnr_list, out_psnr_list = [], []
    in_ssim_list, out_ssim_list = [], []
    times = []

    for fname in clean_files:
      base = os.path.splitext(fname)[0]
      clean_img = cv2.imread(
          os.path.join(clean_dir, fname), cv2.IMREAD_GRAYSCALE
      )
      deg_path = os.path.join(syn_dir, f"{base}{suffix}")
      if not os.path.exists(deg_path):
        continue
      deg_img = cv2.imread(deg_path, cv2.IMREAD_GRAYSCALE)

      t0 = time.perf_counter()
      restored_img, _ = run_document_pipeline(
          deg_img,
          median_k=args.median_k,
          gauss_k=args.gauss_k,
          gamma=args.gamma,
          sharpen_amount=args.sharpen,
      )
      times.append((time.perf_counter() - t0) * 1000.0)

      in_psnr_list.append(compute_psnr(clean_img, deg_img))
      out_psnr_list.append(compute_psnr(clean_img, restored_img))
      in_ssim_list.append(compute_ssim(clean_img, deg_img))
      out_ssim_list.append(compute_ssim(clean_img, restored_img))

    print(
        f"{deg_label:<22} | {np.mean(in_psnr_list):<9.2f} |"
        f" {np.mean(out_psnr_list):<9.2f} | {np.mean(in_ssim_list):<9.4f} |"
        f" {np.mean(out_ssim_list):<9.4f} | {np.mean(times):<10.2f}"
    )

  real_files = sorted(
      [f for f in os.listdir(real_dir) if f.lower().endswith((".png", ".jpg"))]
  )
  real_samples = []
  for fname in real_files:
    base = os.path.splitext(fname)[0]
    real_img = cv2.imread(os.path.join(real_dir, fname), cv2.IMREAD_GRAYSCALE)
    restored_real, stages = run_document_pipeline(
        real_img,
        median_k=args.median_k,
        gauss_k=args.gauss_k,
        gamma=args.gamma,
        sharpen_amount=args.sharpen,
    )
    for st_name, st_img in stages.items():
      cv2.imwrite(
          os.path.join("RESULTS", "final_test_outputs", f"{base}_{st_name}.png"),
          st_img,
      )
    real_samples.append((base, real_img, restored_real))

  if real_samples:
    n = len(real_samples)
    fig, axes = plt.subplots(n, 2, figsize=(10, 3.5 * n))
    if n == 1:
      axes = np.expand_dims(axes, axis=0)
    for i, (base, r_in, r_out) in enumerate(real_samples):
      axes[i, 0].imshow(r_in, cmap="gray")
      axes[i, 0].set_title(f"Real Degraded ({base})")
      axes[i, 0].axis("off")

      axes[i, 1].imshow(r_out, cmap="gray")
      axes[i, 1].set_title(f"Restored Output ({base})")
      axes[i, 1].axis("off")

    plt.tight_layout()
    out_fig = os.path.join("RESULTS", "step7_final_real_degraded.png")
    plt.savefig(out_fig, dpi=200)
    print(f"\nSaved real test comparison figure to: {out_fig}", flush=True)


def main():
  parser = argparse.ArgumentParser(
      description="Classical Document Image Restoration Pipeline"
  )
  parser.add_argument(
      "--input",
      type=str,
      default=None,
      help="Path to a single unseen image to restore",
  )
  parser.add_argument(
      "--output-dir",
      type=str,
      default=os.path.join("RESULTS", "cli_output"),
      help="Directory to save intermediate and final outputs",
  )
  parser.add_argument(
      "--median-k",
      type=int,
      default=3,
      help="Median filter kernel size (odd integer)",
  )
  parser.add_argument(
      "--gauss-k",
      type=int,
      default=3,
      help="Gaussian filter kernel size (odd integer)",
  )
  parser.add_argument(
      "--gamma", type=float, default=0.65, help="Gamma correction factor"
  )
  parser.add_argument(
      "--sharpen", type=float, default=0.6, help="Unsharp masking strength"
  )
  args = parser.parse_args()

  if args.input:
    process_single_image(args)
  else:
    evaluate_held_out_test(args)


if __name__ == "__main__":
  main()