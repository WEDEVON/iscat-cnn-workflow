import os
import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import numpy as np
import matplotlib
# Use Qt5Agg backend; ensure PyQt5 (or PySide2) is installed.
matplotlib.use("Qt5Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # For 3D plotting
from matplotlib.widgets import RectangleSelector, Button
import re
from pathlib import Path

# ----------------------------
# File and Index Loading Section
# ----------------------------

def select_main_folder(root):
    main_folder = filedialog.askdirectory(
        initialdir=r"C:\Users\devon\Desktop\machine\new setup",
        title="Please select the main folder",
        parent=root
    )
    return main_folder

def select_subfolders(root, main_folder):
    subfolders = [f for f in os.listdir(main_folder)
                  if os.path.isdir(os.path.join(main_folder, f))]
    if not subfolders:
        messagebox.showwarning("Warning", "There are no subfolders in the main folder", parent=root)
        return []
    win = tk.Toplevel(root)
    win.title("Please select subfolders to process")
    win.geometry("500x700")
    tk.Label(win, text="Hold Ctrl or Shift to select multiple:").pack(pady=5)
    listbox = tk.Listbox(win, selectmode=tk.MULTIPLE, width=50, height=15)
    listbox.pack(padx=10, pady=5)
    for folder in subfolders:
        listbox.insert(tk.END, folder)
    selected = []
    def on_confirm():
        for index in listbox.curselection():
            selected.append(subfolders[index])
        win.destroy()
    confirm_btn = tk.Button(win, text="Confirm", command=on_confirm)
    confirm_btn.pack(pady=5)
    win.wait_window()
    return [os.path.join(main_folder, folder) for folder in selected]

def read_indices_from_txt(subfolder):
    """
    In the given subfolder, search for the first txt file and read numbers separated by spaces.
    """
    for file in os.listdir(subfolder):
        if file.lower().endswith('.txt'):
            file_path = os.path.join(subfolder, file)
            with open(file_path, 'r') as f:
                content = f.read().strip()
            # Assume numbers are separated by spaces.
            indices = content.split()
            print(f"Indices read: {indices} from {file_path}")
            return indices
    print(f"No txt file found in {subfolder}")
    return []

import re
from pathlib import Path

def _natural_key(s: str):
    # Legacy experiment note retained during repository cleanup.
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', s)]

def _list_tifs_sorted(folder_path):
    p = Path(folder_path)
    files = [str(f) for f in p.iterdir() if f.suffix.lower() in ('.tif', '.tiff')]
    files.sort(key=lambda x: _natural_key(Path(x).name))
    return files

def load_tif_by_index(folder_path, index, mode='auto'):
    """
    mode:
      Legacy workflow note preserved during cleanup.
      Legacy workflow note preserved during cleanup.
      Legacy workflow note preserved during cleanup.
    Legacy workflow note preserved during cleanup.
    """
    folder_lower = str(folder_path).lower()
    if mode == 'auto':
        mode = 'rgb' if 'rgb stack' in folder_lower else 'by_position'

    idx = int(index)
    if idx <= 0:
        print(f"Index must be >=1, got {index}")
        return None

    # Legacy experiment note retained during repository cleanup.
    if mode == 'rgb':
        idx_str = str(idx)
        for file in os.listdir(folder_path):
            fl = file.lower()
            if not fl.endswith(('.tif', '.tiff')):
                continue
            if fl.endswith(f"_{idx_str}.tif") or fl.endswith(f"_{idx_str}.tiff"):
                file_path = os.path.join(folder_path, file)
                img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    print(f"Loaded successfully {file_path}")
                    return img
                else:
                    print(f"Failed to load {file_path}")
        print(f"No tif file matched strict suffix _{idx}.tif(f) in {folder_path}")
        return None

    # Legacy experiment note retained during repository cleanup.
    elif mode == 'by_position':
        files_sorted = _list_tifs_sorted(folder_path)
        if idx > len(files_sorted):
            print(f"Index {idx} out of range: only {len(files_sorted)} tif(s) in {folder_path}")
            return None
        file_path = files_sorted[idx - 1]
        img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            print(f"Loaded successfully {file_path}")
            return img
        else:
            print(f"Failed to load {file_path}")
            return None

    else:
        print(f"Unknown mode: {mode}")
        return None


# ----------------------------
# Convolution and Ratio Calculation Section
# ----------------------------

def multi_conv_once(image):
    """
    Apply a 3x3 averaging convolution kernel to the single-channel image once,
    using float32 precision with BORDER_REPLICATE for boundary padding, then clip to [0,255].
    """
    kernel = np.ones((3, 3), np.float32) / 9.0
    image_f = image.astype(np.float32)
    conv_img = cv2.filter2D(image_f, cv2.CV_32F, kernel, borderType=cv2.BORDER_REPLICATE)
    conv_img = np.clip(conv_img, 0, 255)
    return conv_img

def compute_ratios(img_r, img_g, img_b):
    """
    After cropping out the left 17 columns and bottom 13 rows,
    compute the pixel-wise ratios of the R, G, and B channels.
    Return the ratios as float32 arrays in the range [0, 1].
    """
    crop_r = img_r[0:img_r.shape[0]-13, 17:img_r.shape[1]]
    crop_g = img_g[0:img_g.shape[0]-13, 17:img_g.shape[1]]
    crop_b = img_b[0:img_b.shape[0]-13, 17:img_b.shape[1]]
    conv_r = crop_r.astype(np.float32)
    conv_g = crop_g.astype(np.float32)
    conv_b = crop_b.astype(np.float32)
    eps = 1e-6
    sum_rgb = conv_r + conv_g + conv_b + eps
    ratio_r = conv_r / sum_rgb
    ratio_g = conv_g / sum_rgb
    ratio_b = conv_b / sum_rgb
    return ratio_r, ratio_g, ratio_b

# ----------------------------
# Interactive ROI Selection Section
# ----------------------------
# Two functions are provided:
# 1. select_roi_interactive: for selecting a single ROI.
# 2. select_multiple_roi_interactive: for selecting multiple ROIs (the union of ROIs).

def select_roi_interactive(image):
    """
    Interactive ROI selection using matplotlib (single ROI).
    Three buttons allow ROI type selection:
      - Rectangle: Square ROI using rectangular selection.
      - Circle: Circular ROI (user selects a square region; an inscribed circle is used).
      - Confirm: Confirm selection.
    Returns a binary mask of the same shape as 'image' (ROI pixels = 1, others = 0).
    """
    roi_coords = {'x1': None, 'y1': None, 'x2': None, 'y2': None}
    current_tool = {'shape': 'rectangle'}  # default to rectangle

    fig, ax = plt.subplots()
    ax.imshow(image, cmap='gray')
    ax.set_title("Zoom/Pan and drag to select ROI")
    plt.subplots_adjust(bottom=0.25)

    def on_select(eclick, erelease):
        roi_coords['x1'], roi_coords['y1'] = eclick.xdata, eclick.ydata
        roi_coords['x2'], roi_coords['y2'] = erelease.xdata, erelease.ydata

    rect_selector = RectangleSelector(ax, on_select,
                                      button=[1],
                                      minspanx=1, minspany=1,
                                      spancoords='pixels',
                                      interactive=True)
    rect_selector.set_active(True)

    # Button: Rectangle ROI
    ax_rect = plt.axes([0.1, 0.1, 0.2, 0.075])
    btn_rect = Button(ax_rect, 'Rectangle')
    def rect_button_clicked(event):
        current_tool['shape'] = 'rectangle'
        print("ROI tool set to: Rectangle")
    btn_rect.on_clicked(rect_button_clicked)

    # Button: Circle ROI
    ax_circle = plt.axes([0.4, 0.1, 0.2, 0.075])
    btn_circle = Button(ax_circle, 'Circle')
    def circle_button_clicked(event):
        current_tool['shape'] = 'circle'
        print("ROI tool set to: Circle (select a square region; inscribed circle will be used)")
    btn_circle.on_clicked(circle_button_clicked)

    # Button: Confirm
    ax_confirm = plt.axes([0.7, 0.1, 0.2, 0.075])
    btn_confirm = Button(ax_confirm, 'Confirm')
    def confirm_button_clicked(event):
        plt.close(fig)
    btn_confirm.on_clicked(confirm_button_clicked)

    plt.show(block=True)

    if None in roi_coords.values():
        print("No ROI selected, returning full image mask")
        return np.ones(image.shape, dtype=np.uint8)

    x1 = int(round(min(roi_coords['x1'], roi_coords['x2'])))
    y1 = int(round(min(roi_coords['y1'], roi_coords['y2'])))
    x2 = int(round(max(roi_coords['x1'], roi_coords['x2'])))
    y2 = int(round(max(roi_coords['y1'], roi_coords['y2'])))
    mask = np.zeros(image.shape, dtype=np.uint8)
    if current_tool['shape'] == 'rectangle':
        mask[y1:y2, x1:x2] = 1
    elif current_tool['shape'] == 'circle':
        center = ((x1 + x2) // 2, (y1 + y2) // 2)
        radius = int(min((x2 - x1), (y2 - y1)) // 2)
        Y, X = np.ogrid[:image.shape[0], :image.shape[1]]
        dist_from_center = np.sqrt((X - center[0])**2 + (Y - center[1])**2)
        mask[dist_from_center <= radius] = 1
    return mask

def select_multiple_roi_interactive(image):
    """
    Interactive multiple ROI selection using matplotlib.
    The window provides two buttons:
      - "Add ROI": adds the current ROI selection to a union mask.
      - "Done": finishes selection.
    There is also a button to toggle between "Rectangle" and "Circle" ROI type.
    If no ROI is selected, returns a mask covering the entire image.
    Returns a binary mask of the same shape as 'image' representing the union of selected ROIs.
    """
    union_mask = np.zeros(image.shape, dtype=np.uint8)
    current_roi_coords = {'x1': None, 'y1': None, 'x2': None, 'y2': None}
    current_tool = {'shape': 'rectangle'}  # default
    fig, ax = plt.subplots()
    ax.imshow(image, cmap='gray')
    ax.set_title("Zoom/Pan and select ROI(s). Click 'Add ROI' to add current selection, then 'Done'.")
    plt.subplots_adjust(bottom=0.25)

    def on_select(eclick, erelease):
        current_roi_coords['x1'] = eclick.xdata
        current_roi_coords['y1'] = eclick.ydata
        current_roi_coords['x2'] = erelease.xdata
        current_roi_coords['y2'] = erelease.ydata

    rect_selector = RectangleSelector(ax, on_select,
                                      button=[1],
                                      minspanx=1, minspany=1,
                                      spancoords='pixels',
                                      interactive=True)
    rect_selector.set_active(True)

    # Button: Rectangle ROI
    ax_rect = plt.axes([0.1, 0.15, 0.2, 0.075])
    btn_rect = Button(ax_rect, 'Rectangle')
    def rect_button_clicked(event):
        current_tool['shape'] = 'rectangle'
        print("ROI tool set to: Rectangle")
    btn_rect.on_clicked(rect_button_clicked)

    # Button: Circle ROI
    ax_circle = plt.axes([0.4, 0.15, 0.2, 0.075])
    btn_circle = Button(ax_circle, 'Circle')
    def circle_button_clicked(event):
        current_tool['shape'] = 'circle'
        print("ROI tool set to: Circle (select a square region; inscribed circle will be used)")
    btn_circle.on_clicked(circle_button_clicked)

    # Button: Add ROI
    ax_add = plt.axes([0.1, 0.05, 0.35, 0.075])
    btn_add = Button(ax_add, 'Add ROI')
    def add_roi(event):
        if None in current_roi_coords.values():
            print("No ROI selected to add")
        else:
            x1 = int(round(min(current_roi_coords['x1'], current_roi_coords['x2'])))
            y1 = int(round(min(current_roi_coords['y1'], current_roi_coords['y2'])))
            x2 = int(round(max(current_roi_coords['x1'], current_roi_coords['x2'])))
            y2 = int(round(max(current_roi_coords['y1'], current_roi_coords['y2'])))
            temp_mask = np.zeros(image.shape, dtype=np.uint8)
            if current_tool['shape'] == 'rectangle':
                temp_mask[y1:y2, x1:x2] = 1
            elif current_tool['shape'] == 'circle':
                center = ((x1 + x2) // 2, (y1 + y2) // 2)
                radius = int(min((x2 - x1), (y2 - y1)) // 2)
                Y, X = np.ogrid[:image.shape[0], :image.shape[1]]
                dist_from_center = np.sqrt((X - center[0])**2 + (Y - center[1])**2)
                temp_mask[dist_from_center <= radius] = 1
            nonlocal union_mask
            union_mask = np.maximum(union_mask, temp_mask)
            print("ROI added")
            current_roi_coords['x1'] = None
            current_roi_coords['y1'] = None
            current_roi_coords['x2'] = None
            current_roi_coords['y2'] = None
    btn_add.on_clicked(add_roi)

    # Button: Done
    ax_done = plt.axes([0.6, 0.05, 0.35, 0.075])
    btn_done = Button(ax_done, 'Done')
    btn_done.on_clicked(lambda event: plt.close(fig))

    plt.show(block=True)

    if np.sum(union_mask) == 0:
        print("No ROI selected, returning full image mask")
        return np.ones(image.shape, dtype=np.uint8)
    return union_mask

# ----------------------------
# Plotting Functions (with optional mask to highlight ROI data points)
# ----------------------------

def plot_pixel_scatter_3d(ratio_r, ratio_g, ratio_b, out_folder, stage, mask=None, suffix=""):
    """
    Plot a 3D scatter plot of the RGB ratios.
    If a 'mask' is provided, highlight ROI data points in red.
    """
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(ratio_r.flatten(), ratio_g.flatten(), ratio_b.flatten(), s=1, c='blue', alpha=0.5)
    if mask is not None:
        r_sel = ratio_r[mask == 1]
        g_sel = ratio_g[mask == 1]
        b_sel = ratio_b[mask == 1]
        ax.scatter(r_sel.flatten(), g_sel.flatten(), b_sel.flatten(), s=1, c='red', alpha=0.5)
    ax.set_xlabel("445nm Ratio")
    ax.set_ylabel("405nm Ratio")
    ax.set_zlabel("520nm Ratio")
    ax.set_title(f"Stage {stage} 3D Scatter Plot")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_zlim(0, 1)
    save_path = os.path.join(out_folder, f"pixel_scatter_3d_stage{stage}{suffix}.png")
    plt.savefig(save_path)
    plt.close()
    print(f"Stage {stage} 3D scatter plot saved to: {save_path}")

def plot_pixel_scatter_2d(x, y, xlabel, ylabel, out_folder, stage, plane_label, mask=None, suffix=""):
    """
    Plot a 2D scatter plot (e.g., xy, xz, or yz plane).
    If a 'mask' is provided, highlight ROI data points in red.
    """
    plt.figure(figsize=(8, 8))
    plt.scatter(x.flatten(), y.flatten(), s=1, c='blue', alpha=0.5)
    if mask is not None:
        sel = (mask == 1)
        plt.scatter(x[sel].flatten(), y[sel].flatten(), s=1, c='red', alpha=0.5)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.title(f"Stage {stage} {plane_label} Plane Scatter")
    save_path = os.path.join(out_folder, f"pixel_scatter_{plane_label}_stage{stage}{suffix}.png")
    plt.savefig(save_path)
    plt.close()
    print(f"Stage {stage} {plane_label} plane scatter plot saved to: {save_path}")

def plot_pixel_ratio_distribution(r_ratio, g_ratio, b_ratio, out_folder, stage, num_bins=100, suffix=""):
    """
    Save two plots for the given ratios:
      (A) Overlapping histograms for R/G/B ratios in [0,1]
      (B) Bar chart of mean ± SD for R/G/B ratios
    `suffix` lets you distinguish full-image ("") vs ROI ("_region") calls.
    """
    # Ensure arrays are 1D
    r = np.asarray(r_ratio).ravel()
    g = np.asarray(g_ratio).ravel()
    b = np.asarray(b_ratio).ravel()

    # --- (A) Overlapping histograms ---
    plt.figure(figsize=(8, 6))
    plt.hist(r, bins=num_bins, range=(0, 1), alpha=0.5, label="445nm Ratio", density=True)
    plt.hist(g, bins=num_bins, range=(0, 1), alpha=0.5, label="405nm Ratio", density=True)
    plt.hist(b, bins=num_bins, range=(0, 1), alpha=0.5, label="520nm Ratio", density=True)
    plt.xlabel("Ratio (0–1)")
    plt.ylabel("Density")
    plt.title(f"Stage {stage} Ratio Distributions{(' ' + suffix) if suffix else ''}")
    plt.legend()
    save_path_hist = os.path.join(out_folder, f"ratio_hist_stage{stage}{suffix}.png")
    plt.savefig(save_path_hist, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Stage {stage} ratio histograms saved to: {save_path_hist}")

    # --- (B) Mean ± SD bar chart ---
    means = [r.mean(), g.mean(), b.mean()]
    stds  = [r.std(ddof=1), g.std(ddof=1), b.std(ddof=1)]
    labels = ["445nm", "405nm", "520nm"]

    plt.figure(figsize=(6, 6))
    x = np.arange(len(labels))
    plt.bar(x, means, yerr=stds, capsize=4)
    plt.xticks(x, labels)
    plt.ylim(0, 1)
    plt.ylabel("Ratio (mean ± SD)")
    plt.title(f"Stage {stage} Ratio Summary{(' ' + suffix) if suffix else ''}")
    save_path_bar = os.path.join(out_folder, f"ratio_bar_stage{stage}{suffix}.png")
    plt.savefig(save_path_bar, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Stage {stage} ratio bar chart saved to: {save_path_bar}")

# ----------------------------
# Main Processing Function
# ----------------------------

def process_subfolder(subfolder, num_conv=10, num_bins=100):
    cam1_flip_path = os.path.join(subfolder, "Cam 1 flip")
    cam2_bgc_path  = os.path.join(subfolder, "Cam 2_bgc")
    cam3_bgc_path  = os.path.join(subfolder, "Cam 3_bgc")
    rgb_stack_path = os.path.join(subfolder, "RGB stack")

    indices = read_indices_from_txt(subfolder)
    if not indices:
        print("No indices found, skipping subfolder:", subfolder)
        return

    output_base = os.path.join(subfolder, "ProcessedResults")
    os.makedirs(output_base, exist_ok=True)

    # Legacy experiment note retained during repository cleanup.
    first_roi_mask_full = None
    # Legacy experiment note retained during repository cleanup.
    multi_roi_chosen = None
    # ----------------------------------------------------------

    for idx in indices:
        print(f"Processing image index {idx} ...")
        img_r0 = load_tif_by_index(cam1_flip_path, idx, mode='by_position')
        img_g0 = load_tif_by_index(cam2_bgc_path,  idx, mode='by_position')
        img_b0 = load_tif_by_index(cam3_bgc_path,  idx, mode='by_position')
        if img_r0 is None or img_g0 is None or img_b0 is None:
            print(f"Incomplete image loading for index {idx}, skipping.")
            continue
        if not (img_r0.shape == img_g0.shape == img_b0.shape):
            print(f"Image dimensions do not match for index {idx}, skipping.")
            continue

        # Legacy experiment note retained during repository cleanup.
        rgb_img = load_tif_by_index(rgb_stack_path, idx, mode='rgb')
        if rgb_img is None:
            print(f"RGB stack image for index {idx} not found, fallback to Cam 1")
            rgb_img = img_r0.copy()

        # Legacy experiment note retained during repository cleanup.
        if first_roi_mask_full is None:
            # Legacy experiment note retained during repository cleanup.
            if multi_roi_chosen is None:
                ans = input("Do you want to select multiple ROIs for this image? (y/n): ").strip().lower()
                multi_roi_chosen = ans.startswith('y')

            if multi_roi_chosen:
                mask = select_multiple_roi_interactive(rgb_img)
            else:
                mask = select_roi_interactive(rgb_img)

            first_roi_mask_full = (mask == 1).astype(np.uint8)
        else:
            # Legacy experiment note retained during repository cleanup.
            mask = first_roi_mask_full
            if mask.shape != rgb_img.shape:
                mask = cv2.resize(mask, (rgb_img.shape[1], rgb_img.shape[0]), interpolation=cv2.INTER_NEAREST)
            mask = (mask == 1).astype(np.uint8)
        # ------------------------------------------------------

        # Legacy experiment note retained during repository cleanup.
        mask_bool_cropped = mask[0:mask.shape[0]-13, 17:mask.shape[1]] == 1

        stages = {0: {'R': img_r0, 'G': img_g0, 'B': img_b0}}
        for i in range(1, num_conv+1):
            prev = stages[i-1]
            stages[i] = {
                'R': multi_conv_once(prev['R']),
                'G': multi_conv_once(prev['G']),
                'B': multi_conv_once(prev['B'])
            }

        out_folder = os.path.join(output_base, f"Image_{idx}")
        os.makedirs(out_folder, exist_ok=True)

        for stage in [0, 3, 10]:
            if stage not in stages:
                print(f"Stage {stage} image not found.")
                continue

            r_ratio, g_ratio, b_ratio = compute_ratios(stages[stage]['R'],
                                                       stages[stage]['G'],
                                                       stages[stage]['B'])

            full_ratio_txt_path = os.path.join(out_folder, f"ratios_stage{stage}.txt")
            np.savetxt(full_ratio_txt_path,
                       np.column_stack((r_ratio.ravel(), g_ratio.ravel(), b_ratio.ravel())),
                       fmt="%.6f", header="R G B", comments="")
            print(f"Stage {stage} full image ratios saved to: {full_ratio_txt_path}")

            # Legacy experiment note retained during repository cleanup.
            plot_pixel_ratio_distribution(r_ratio, g_ratio, b_ratio, out_folder, stage, num_bins=num_bins, suffix="")
            plot_pixel_scatter_3d(r_ratio, g_ratio, b_ratio, out_folder, stage, mask=mask_bool_cropped, suffix="")
            plot_pixel_scatter_2d(r_ratio, g_ratio, "445nm Ratio", "405nm Ratio", out_folder, stage, "xy", mask=mask_bool_cropped, suffix="")
            plot_pixel_scatter_2d(r_ratio, b_ratio, "445nm Ratio", "520nm Ratio", out_folder, stage, "xz", mask=mask_bool_cropped, suffix="")
            plot_pixel_scatter_2d(g_ratio, b_ratio, "405nm Ratio", "520nm Ratio", out_folder, stage, "yz", mask=mask_bool_cropped, suffix="")

            # Legacy experiment note retained during repository cleanup.
            r_ratio_roi = r_ratio[mask_bool_cropped]
            g_ratio_roi = g_ratio[mask_bool_cropped]
            b_ratio_roi = b_ratio[mask_bool_cropped]

            roi_ratio_txt_path = os.path.join(out_folder, f"ratios_stage{stage}_ROI.txt")
            np.savetxt(roi_ratio_txt_path,
                       np.column_stack((r_ratio_roi.ravel(), g_ratio_roi.ravel(), b_ratio_roi.ravel())),
                       fmt="%.6f", header="R G B", comments="")
            print(f"Stage {stage} ROI ratios saved to: {roi_ratio_txt_path}")

            plot_pixel_ratio_distribution(r_ratio_roi, g_ratio_roi, b_ratio_roi, out_folder, stage, num_bins=num_bins, suffix="_region")

            # ROI 3D/2D
            fig = plt.figure(figsize=(8, 8)); ax = plt.axes(projection='3d')
            ax.scatter(r_ratio_roi.ravel(), g_ratio_roi.ravel(), b_ratio_roi.ravel(), s=1, c='red', alpha=0.5)
            ax.set_xlabel("445nm Ratio"); ax.set_ylabel("405nm Ratio"); ax.set_zlabel("520nm Ratio")
            ax.set_title(f"Stage {stage} 3D Scatter Plot (ROI)")
            ax.set_xlim(0,1); ax.set_ylim(0,1); ax.set_zlim(0,1)
            plt.savefig(os.path.join(out_folder, f"pixel_scatter_3d_stage{stage}_ROI.png")); plt.close()

            plt.figure(figsize=(8,8)); plt.scatter(r_ratio_roi, g_ratio_roi, s=1, c='red', alpha=0.5)
            plt.xlabel("445nm Ratio"); plt.ylabel("405nm Ratio"); plt.xlim(0,1); plt.ylim(0,1)
            plt.title(f"Stage {stage} XY Plane Scatter (ROI)")
            plt.savefig(os.path.join(out_folder, f"pixel_scatter_xy_stage{stage}_ROI.png")); plt.close()

            plt.figure(figsize=(8,8)); plt.scatter(r_ratio_roi, b_ratio_roi, s=1, c='red', alpha=0.5)
            plt.xlabel("445nm Ratio"); plt.ylabel("520nm Ratio"); plt.xlim(0,1); plt.ylim(0,1)
            plt.title(f"Stage {stage} XZ Plane Scatter (ROI)")
            plt.savefig(os.path.join(out_folder, f"pixel_scatter_xz_stage{stage}_ROI.png")); plt.close()

            plt.figure(figsize=(8,8)); plt.scatter(g_ratio_roi, b_ratio_roi, s=1, c='red', alpha=0.5)
            plt.xlabel("405nm Ratio"); plt.ylabel("520nm Ratio"); plt.xlim(0,1); plt.ylim(0,1)
            plt.title(f"Stage {stage} YZ Plane Scatter (ROI)")
            plt.savefig(os.path.join(out_folder, f"pixel_scatter_yz_stage{stage}_ROI.png")); plt.close()

        if 10 in stages:
            final_conv = cv2.merge([stages[10]['B'], stages[10]['G'], stages[10]['R']])
            cv2.imwrite(os.path.join(out_folder, "merged_conv_stage10.png"), final_conv)
            print("Final convolution result saved to:", os.path.join(out_folder, "merged_conv_stage10.png"))

        cv2.waitKey(1)

    cv2.destroyAllWindows()


# ----------------------------
# Main Function Entry Point
# ----------------------------

def main():
    root = tk.Tk()
    root.withdraw()  # Hide the main window
    main_folder = select_main_folder(root)
    if not main_folder:
        print("No main folder selected")
        return
    subfolder_list = select_subfolders(root, main_folder)
    if not subfolder_list:
        print("No subfolders selected")
        return
    for subfolder in subfolder_list:
        print("Processing subfolder:", subfolder)
        process_subfolder(subfolder, num_conv=10, num_bins=100)

if __name__ == "__main__":
    main()
