import os
import cv2
import numpy as np


def add_gaussian_noise(img, mean=0.0, sigma=20.0):
  """Add Gaussian noise to a grayscale image."""
  noise = np.random.normal(mean, sigma, img.shape).astype(np.float32)
  noisy = np.clip(img.astype(np.float32) + noise, 0, 255)
  return noisy.astype(np.uint8)


def add_salt_and_pepper_noise(img, amount=0.03, salt_vs_pepper=0.5):
  """Add Salt-and-Pepper impulse noise to a grayscale image."""
  noisy = img.copy()
  num_pixels = img.size

  # White pixels (Salt = 255)
  num_salt = int(np.ceil(amount * num_pixels * salt_vs_pepper))
  coords_salt = [np.random.randint(0, i, num_salt) for i in img.shape]
  noisy[coords_salt[0], coords_salt[1]] = 255

  # Black pixels (Pepper = 0)
  num_pepper = int(np.ceil(amount * num_pixels * (1.0 - salt_vs_pepper)))
  coords_pepper = [np.random.randint(0, i, num_pepper) for i in img.shape]
  noisy[coords_pepper[0], coords_pepper[1]] = 0
  return noisy


def add_uneven_illumination(img, strength=0.55):
  """Simulate uneven illumination / shading gradient across the document."""
  h, w = img.shape
  x = np.linspace(-1.0, 1.0, w)
  y = np.linspace(-1.0, 1.0, h)
  X, Y = np.meshgrid(x, y)

  gradient = 1.0 - strength * ((X + 1.0) / 2.0) * (
      0.6 + 0.4 * ((Y + 1.0) / 2.0)
  )
  gradient = np.clip(gradient, 0.2, 1.0)

  degraded = np.clip(img.astype(np.float32) * gradient, 0, 255)
  return degraded.astype(np.uint8)


def add_blur(img, ksize=7):
  """Apply Gaussian blur degradation."""
  if ksize % 2 == 0:
    ksize += 1
  return cv2.GaussianBlur(img, (ksize, ksize), sigmaX=2.0)


def process_folder(clean_dir, out_dir):
  if not os.path.exists(clean_dir):
    print(f"Warning: Directory not found -> {clean_dir}")
    return

  os.makedirs(out_dir, exist_ok=True)
  valid_exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
  files = sorted(
      [f for f in os.listdir(clean_dir) if f.lower().endswith(valid_exts)]
  )

  if not files:
    print(f"Warning: No images found inside -> {clean_dir}")
    return

  for fname in files:
    path = os.path.join(clean_dir, fname)
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
      print(f"Error: Could not read image -> {fname}")
      continue

    base_name, _ = os.path.splitext(fname)

    # Save standardized clean reference and 4 synthetic degradations
    cv2.imwrite(os.path.join(out_dir, f"{base_name}_clean.png"), img)
    cv2.imwrite(
        os.path.join(out_dir, f"{base_name}_gaussian.png"),
        add_gaussian_noise(img),
    )
    cv2.imwrite(
        os.path.join(out_dir, f"{base_name}_sp.png"),
        add_salt_and_pepper_noise(img),
    )
    cv2.imwrite(
        os.path.join(out_dir, f"{base_name}_illum.png"),
        add_uneven_illumination(img),
    )
    cv2.imwrite(
        os.path.join(out_dir, f"{base_name}_blur.png"), add_blur(img)
    )

  print(f"Successfully processed {len(files)} images from {clean_dir} -> {out_dir}")


if __name__ == "__main__":
  # Fix random seed for reproducibility
  np.random.seed(42)

  # Generate degradations for development set
  process_folder(
      clean_dir=os.path.join("DATA", "dev_clean"),
      out_dir=os.path.join("DATA", "dev_synthetic_degraded"),
  )

  # Generate degradations for held-out test set
  process_folder(
      clean_dir=os.path.join("DATA", "final_test_clean"),
      out_dir=os.path.join("DATA", "final_test_synthetic_degraded"),
  )