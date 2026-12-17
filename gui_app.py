import os
import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk


def apply_restoration_pipeline(img_gray: np.ndarray, median_k: int, gaussian_k: int, gamma: float, sharpen_strength: float):
    """Applies the classical restoration pipeline and returns intermediate and final images."""
    median_k = max(1, int(median_k))
    if median_k % 2 == 0:
        median_k += 1

    gaussian_k = max(1, int(gaussian_k))
    if gaussian_k % 2 == 0:
        gaussian_k += 1

    # Stage 1: Spatial Denoising (Median followed by Gaussian)
    denoised = cv2.medianBlur(img_gray, median_k) if median_k > 1 else img_gray.copy()
    denoised = cv2.GaussianBlur(denoised, (gaussian_k, gaussian_k), 0) if gaussian_k > 1 else denoised

    # Stage 2: Illumination Correction (Gamma Transformation)
    gamma = max(0.1, float(gamma))
    normalized = denoised.astype(np.float32) / 255.0
    illum_corrected = np.clip(np.power(normalized, gamma) * 255.0, 0, 255).astype(np.uint8)

    # Stage 3: Detail & Edge Enhancement (Unsharp Masking)
    blurred_for_unsharp = cv2.GaussianBlur(illum_corrected, (5, 5), 1.0)
    sharpened = cv2.addWeighted(
        illum_corrected, 1.0 + sharpen_strength,
        blurred_for_unsharp, -sharpen_strength,
        0
    )
    final_restored = np.clip(sharpened, 0, 255).astype(np.uint8)

    return denoised, illum_corrected, final_restored


class RestorationGUI:
    # Clean Light & Eye-Friendly Palette
    BG_MAIN = "#f4f6f9"
    BG_HEADER = "#ffffff"
    BG_CARD = "#ffffff"
    BG_CARD_HEADER = "#eef2f6"
    BG_CONTROL = "#ffffff"
    BORDER_COLOR = "#d1d9e2"
    TEXT_PRIMARY = "#1e293b"
    TEXT_SECONDARY = "#475569"
    ACCENT_BLUE = "#2563eb"
    ACCENT_GREEN = "#16a34a"
    ACCENT_SLATE = "#64748b"

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Classical Scanned Document Restoration System")
        self.root.geometry("1340x820")
        self.root.minsize(1100, 700)
        self.root.configure(bg=self.BG_MAIN)

        self.current_image_path = None
        self.img_gray = None
        self.stages = {}
        self.photo_refs = {}

        self._build_ui()

    def _build_ui(self):
        # 1. Top Title Bar
        title_bar = tk.Frame(self.root, bg=self.BG_HEADER, pady=12, padx=22)
        title_bar.pack(fill=tk.X)

        tk.Label(
            title_bar,
            text="Classical Scanned Document Restoration System",
            bg=self.BG_HEADER,
            fg=self.TEXT_PRIMARY,
            font=("Segoe UI", 14, "bold")
        ).pack(side=tk.LEFT)

        tk.Frame(self.root, bg=self.BORDER_COLOR, height=1).pack(fill=tk.X)

        # 2. Action Toolbar
        toolbar = tk.Frame(self.root, bg=self.BG_MAIN, pady=12, padx=22)
        toolbar.pack(fill=tk.X)

        self._make_button(toolbar, "📂  Load Image...", self.load_image, self.ACCENT_BLUE).pack(side=tk.LEFT, padx=(0, 10))
        self._make_button(toolbar, "↺  Reset Defaults", self.reset_defaults, self.ACCENT_SLATE).pack(side=tk.LEFT, padx=(0, 10))
        self._make_button(toolbar, "💾  Save All Stages", self.save_outputs, self.ACCENT_GREEN).pack(side=tk.LEFT, padx=(0, 18))

        self.lbl_status_dot = tk.Label(
            toolbar, text="●", bg=self.BG_MAIN, fg="#94a3b8", font=("Segoe UI", 11)
        )
        self.lbl_status_dot.pack(side=tk.LEFT, padx=(0, 6))

        self.lbl_status = tk.Label(
            toolbar,
            text="No image loaded. Click 'Load Image...' to select a document.",
            bg=self.BG_MAIN,
            fg=self.TEXT_SECONDARY,
            font=("Segoe UI", 10)
        )
        self.lbl_status.pack(side=tk.LEFT)

        # 3. Processing Parameters Panel
        param_outer = tk.Frame(
            self.root, bg=self.BG_CONTROL, padx=22, pady=12,
            highlightbackground=self.BORDER_COLOR, highlightthickness=1
        )
        param_outer.pack(fill=tk.X, padx=22, pady=(0, 12))

        tk.Label(
            param_outer,
            text="Processing Parameters",
            bg=self.BG_CONTROL,
            fg=self.TEXT_PRIMARY,
            font=("Segoe UI", 10, "bold")
        ).pack(anchor="w", pady=(0, 8))

        sliders_row = tk.Frame(param_outer, bg=self.BG_CONTROL)
        sliders_row.pack(fill=tk.X)

        self.var_median = tk.IntVar(value=3)
        self.var_gaussian = tk.IntVar(value=3)
        self.var_gamma = tk.DoubleVar(value=0.65)
        self.var_sharpen = tk.DoubleVar(value=0.80)

        self._build_stepper_slider(sliders_row, "Median Kernel (Odd)", self.var_median, 1, 9, 2, 0, is_int=True)
        self._build_stepper_slider(sliders_row, "Gaussian Kernel (Odd)", self.var_gaussian, 1, 9, 2, 1, is_int=True)
        self._build_stepper_slider(sliders_row, "Gamma (Illumination)", self.var_gamma, 0.20, 2.00, 0.05, 2, is_int=False)
        self._build_stepper_slider(sliders_row, "Sharpen Strength", self.var_sharpen, 0.00, 2.50, 0.10, 3, is_int=False)

        # 4. 2x2 Comparison Grid
        grid_frame = tk.Frame(self.root, bg=self.BG_MAIN, padx=16, pady=4)
        grid_frame.pack(fill=tk.BOTH, expand=True)

        for r in range(2):
            grid_frame.rowconfigure(r, weight=1)
        for c in range(2):
            grid_frame.columnconfigure(c, weight=1)

        default_titles = [
            ("0_input", "0. Original Input Image (Degraded Document)"),
            ("1_denoised", "1. Stage 1: Denoised (Median 3x3 + Gaussian 3x3)"),
            ("2_illum_corrected", "2. Stage 2: Illumination Corrected (Gamma = 0.65)"),
            ("3_final_restored", "3. Stage 3: Final Restored (Unsharp Masking, Strength = 0.80)")
        ]

        self.card_titles = {}
        self.image_labels = {}

        for idx, (key, title) in enumerate(default_titles):
            row, col = divmod(idx, 2)
            card = tk.Frame(
                grid_frame,
                bg=self.BG_CARD,
                highlightbackground=self.BORDER_COLOR,
                highlightthickness=1
            )
            card.grid(row=row, column=col, padx=8, pady=8, sticky="nsew")

            header = tk.Frame(card, bg=self.BG_CARD_HEADER, pady=7, padx=12)
            header.pack(fill=tk.X)

            lbl_title = tk.Label(
                header,
                text=title,
                bg=self.BG_CARD_HEADER,
                fg=self.TEXT_PRIMARY,
                font=("Segoe UI", 10, "bold"),
                anchor="w"
            )
            lbl_title.pack(fill=tk.X)
            self.card_titles[key] = lbl_title

            lbl_img = tk.Label(
                card,
                bg="#f8fafc",
                text="Load an image to preview stage output",
                fg="#64748b",
                font=("Segoe UI", 10)
            )
            lbl_img.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
            self.image_labels[key] = lbl_img

    def _make_button(self, parent, text, command, bg_color):
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg_color,
            fg="#ffffff",
            activebackground=bg_color,
            activeforeground="#ffffff",
            font=("Segoe UI", 10, "bold"),
            padx=16,
            pady=7,
            relief=tk.FLAT,
            cursor="hand2",
            bd=0
        )

    def _build_stepper_slider(self, parent, label_text, variable, min_val, max_val, step, col, is_int=True):
        parent.columnconfigure(col, weight=1)
        container = tk.Frame(parent, bg=self.BG_CONTROL, padx=10)
        container.grid(row=0, column=col, sticky="ew")

        tk.Label(
            container,
            text=label_text,
            bg=self.BG_CONTROL,
            fg=self.TEXT_SECONDARY,
            font=("Segoe UI", 9, "bold")
        ).pack(anchor="w", pady=(0, 4))

        ctrl_row = tk.Frame(container, bg=self.BG_CONTROL)
        ctrl_row.pack(fill=tk.X)

        def adjust(delta):
            new_val = variable.get() + delta
            if is_int:
                new_val = int(round(new_val))
                if new_val % 2 == 0:
                    new_val += (1 if delta > 0 else -1)
                new_val = max(min_val, min(max_val, new_val))
                variable.set(new_val)
            else:
                new_val = round(max(min_val, min(max_val, new_val)), 2)
                variable.set(new_val)
            self.update_pipeline()

        btn_minus = tk.Button(
            ctrl_row, text="−", command=lambda: adjust(-step),
            bg="#e2e8f0", fg=self.TEXT_PRIMARY, font=("Segoe UI", 10, "bold"),
            width=3, relief=tk.FLAT, cursor="hand2"
        )
        btn_minus.pack(side=tk.LEFT)

        scale = tk.Scale(
            ctrl_row,
            variable=variable,
            from_=min_val,
            to=max_val,
            resolution=step,
            orient=tk.HORIZONTAL,
            showvalue=False,
            bg=self.BG_CONTROL,
            troughcolor="#cbd5e1",
            activebackground=self.ACCENT_BLUE,
            highlightthickness=0,
            bd=0,
            sliderrelief=tk.FLAT,
            command=lambda _: self.update_pipeline()
        )
        scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)

        btn_plus = tk.Button(
            ctrl_row, text="+", command=lambda: adjust(step),
            bg="#e2e8f0", fg=self.TEXT_PRIMARY, font=("Segoe UI", 10, "bold"),
            width=3, relief=tk.FLAT, cursor="hand2"
        )
        btn_plus.pack(side=tk.LEFT, padx=(0, 6))

        val_badge = tk.Label(
            ctrl_row,
            textvariable=variable,
            bg="#eef2f6",
            fg=self.TEXT_PRIMARY,
            font=("Consolas", 10, "bold"),
            width=5,
            pady=3
        )
        val_badge.pack(side=tk.LEFT)

    def load_image(self):
        file_path = filedialog.askopenfilename(
            title="Select Degraded Document Image",
            filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("All Files", "*.*")]
        )
        if not file_path:
            return

        img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            messagebox.showerror("Error", "Could not read the selected image file.")
            return

        self.current_image_path = file_path
        self.img_gray = img
        self.lbl_status_dot.config(fg="#16a34a")
        self.lbl_status.config(
            text=f"Loaded: {os.path.basename(file_path)}   |   Resolution: {img.shape[1]}x{img.shape[0]}",
            fg=self.TEXT_PRIMARY
        )
        self.update_pipeline()

    def reset_defaults(self):
        self.var_median.set(3)
        self.var_gaussian.set(3)
        self.var_gamma.set(0.65)
        self.var_sharpen.set(0.80)
        self.update_pipeline()

    def update_pipeline(self):
        median_k = self.var_median.get()
        if median_k % 2 == 0:
            median_k += 1
            self.var_median.set(median_k)

        gaussian_k = self.var_gaussian.get()
        if gaussian_k % 2 == 0:
            gaussian_k += 1
            self.var_gaussian.set(gaussian_k)

        gamma = round(self.var_gamma.get(), 2)
        sharpen = round(self.var_sharpen.get(), 2)

        # Update dynamic card headers
        self.card_titles["1_denoised"].config(
            text=f"1. Stage 1: Denoised (Median {median_k}x{median_k} + Gaussian {gaussian_k}x{gaussian_k})"
        )
        self.card_titles["2_illum_corrected"].config(
            text=f"2. Stage 2: Illumination Corrected (Gamma = {gamma:.2f})"
        )
        self.card_titles["3_final_restored"].config(
            text=f"3. Stage 3: Final Restored (Unsharp Masking, Strength = {sharpen:.2f})"
        )

        if self.img_gray is None:
            return

        denoised, illum, final_img = apply_restoration_pipeline(
            self.img_gray, median_k, gaussian_k, gamma, sharpen
        )

        self.stages = {
            "0_input": self.img_gray,
            "1_denoised": denoised,
            "2_illum_corrected": illum,
            "3_final_restored": final_img,
        }

        for key, img_arr in self.stages.items():
            self._render_image(key, img_arr)

    def _render_image(self, key: str, img_arr: np.ndarray):
        max_w, max_h = 580, 265
        h, w = img_arr.shape
        scale = min(max_w / w, max_h / h)
        new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))

        resized = cv2.resize(img_arr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        pil_img = Image.fromarray(resized)
        tk_img = ImageTk.PhotoImage(pil_img)

        self.photo_refs[key] = tk_img
        self.image_labels[key].config(image=tk_img, text="")

    def save_outputs(self):
        if not self.stages or self.current_image_path is None:
            messagebox.showwarning("Warning", "Please load an image first.")
            return

        out_dir = os.path.join("RESULTS", "gui_output")
        os.makedirs(out_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(self.current_image_path))[0]

        for stage_key, img_arr in self.stages.items():
            out_path = os.path.join(out_dir, f"{base_name}_{stage_key}.png")
            cv2.imwrite(out_path, img_arr)

        self.lbl_status.config(text=f"Saved all 4 stages to {out_dir}")
        messagebox.showinfo("Saved", "Intermediate and final outputs saved to: " + os.path.abspath(out_dir))


if __name__ == "__main__":
    root = tk.Tk()
    app = RestorationGUI(root)
    root.mainloop()