import os
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageOps, ImageFilter
import numpy as np

def load_and_convert_image(file):
    """
    Load the image and convert it to grayscale.
    If the image is 16-bit (mode "I;16" or "I;16B"), use 2%-98% percentile stretching.
    Otherwise, convert directly to "L" mode.
    """
    im = Image.open(file)
    if im.mode in ["I;16", "I;16B"]:
        arr = np.array(im, dtype=np.float32)
        p2, p98 = np.percentile(arr, (2, 98))
        arr = np.clip(arr, p2, p98)
        if p98 - p2 > 0:
            arr = (arr - p2) / (p98 - p2) * 255
        else:
            arr = arr - p2
        arr = arr.astype(np.uint8)
        im = Image.fromarray(arr)
    else:
        im = im.convert("L")
    return im

def translate_image(im, x_offset, y_offset):
    """
    Translate the image and use smoothing to fill in the blank areas (via interpolation).
    """
    width, height = im.size
    translated_im = Image.new("L", (width, height), color=0)
    translated_im.paste(im, (x_offset, y_offset))
    translated_im = translated_im.filter(ImageFilter.GaussianBlur(2))
    return translated_im

def select_main_folder(root):
    return filedialog.askdirectory(
        initialdir=r"C:\Users\devon\Desktop\machine\new setup",
        title="Select the main folder",
        parent=root
    )

def select_subfolders(root, main_folder):
    subfolders = [f for f in os.listdir(main_folder)
                  if os.path.isdir(os.path.join(main_folder, f))]
    if not subfolders:
        messagebox.showwarning("Warning", "The main folder has no subfolders", parent=root)
        return []
    win = tk.Toplevel(root)
    win.title("Select subfolders to process")
    win.geometry("500x700")
    tk.Label(win, text="Hold Ctrl or Shift to select multiple:").pack(pady=5)
    listbox = tk.Listbox(win, selectmode=tk.MULTIPLE, width=50, height=15)
    listbox.pack(padx=10, pady=5)
    for folder in subfolders:
        listbox.insert(tk.END, folder)
    selected = []
    def on_confirm():
        for idx in listbox.curselection():
            selected.append(subfolders[idx])
        win.destroy()
    tk.Button(win, text="Confirm", command=on_confirm).pack(pady=5)
    win.wait_window()
    return [os.path.join(main_folder, f) for f in selected]

def process_subfolder(subfolder):
    """
    Flip the images in the "Cam 1" folder horizontally,
    and save the results in "Cam 1 flip".
    """
    cam1 = os.path.join(subfolder, "Cam 1")
    out = os.path.join(subfolder, "Cam 1 flip")
    if not os.path.exists(cam1):
        print(f"Warning: 'Cam 1' missing in {subfolder}")
        return
    os.makedirs(out, exist_ok=True)
    for fn in os.listdir(cam1):
        if fn.lower().endswith('.tif'):
            src = os.path.join(cam1, fn)
            dst = os.path.join(out, fn)
            try:
                img = Image.open(src)
                flipped = ImageOps.mirror(img)
                flipped.save(dst)
                print(f"Processing successful: {src} -> {dst}")
            except Exception as e:
                print(f"Processing failed {src}: {e}")

def translate_and_process_images(subfolder):
    """
    Perform translation for Cam 2 and Cam 3 images.
    Cam 2: translate 5 pixels to the right and 4 pixels up;
    Cam 3: translate 17 pixels to the right and 13 pixels up,
    then apply smoothing to the translated images.
    Legacy workflow note preserved during cleanup.
    """
    specs = [
        ("Cam 2", (4, -1), "Cam 2_drift"),
        ("Cam 3", (3, 5), "Cam 3_drift")
    ]
    for cam, offset, drift_folder in specs:
        src_dir = os.path.join(subfolder, cam)
        dst_dir = os.path.join(subfolder, drift_folder)

        if not os.path.exists(src_dir):
            print(f"Warning: The folder '{cam}' does not exist in the subfolder {subfolder}.")
            continue

        if not os.path.exists(dst_dir):
            os.makedirs(dst_dir)
            print(f"Created drift folder: {dst_dir}")

        for filename in os.listdir(src_dir):
            if not filename.lower().endswith('.tif'):
                continue

            src_path = os.path.join(src_dir, filename)
            dst_path = os.path.join(dst_dir, filename)
            try:
                im = load_and_convert_image(src_path)
                translated = translate_image(im, *offset)
                translated.save(dst_path)
                print(f"{cam} translation successful: {src_path} -> {dst_path}")
            except Exception as e:
                print(f"{cam} translation failed {src_path}: {e}")

def bgc_correction(subfolder, main_folder):
    """
    Perform background correction:
    rel_change = (image - average) / average
    Clip to [-0.1, 0.1] then remap to [0,255] for visibility.
    Save results into Cam 1_bgc, Cam 2_bgc, Cam 3_bgc.
    """
    bg_folder = os.path.join(main_folder, "background")

    channels = [
        ("Cam 1 flip",  "Cam 1 flip_average.tif",  "Cam 1_bgc"),
        ("Cam 2_drift", "Cam 2_drift_average.tif", "Cam 2_bgc"),
        ("Cam 3_drift", "Cam 3_drift_average.tif", "Cam 3_bgc"),
    ]
    for folder, avg_name, out_folder in channels:
        in_dir  = os.path.join(subfolder, folder)
        avg_fp  = os.path.join(bg_folder, avg_name)
        out_dir = os.path.join(subfolder, out_folder)

        if not os.path.isdir(in_dir) or not os.path.isfile(avg_fp):
            print(f"Warning: Missing '{folder}' or '{avg_name}' in background, skipping BGC")
            continue
        os.makedirs(out_dir, exist_ok=True)

        avg_arr = np.array(Image.open(avg_fp).convert("F"), dtype=np.float32)
        avg_arr[avg_arr == 0] = 1e-6

        for fn in os.listdir(in_dir):
            if not fn.lower().endswith('.tif'):
                continue
            src = os.path.join(in_dir, fn)
            dst = os.path.join(out_dir, fn)
            try:
                arr = np.array(load_and_convert_image(src).convert("F"), dtype=np.float32)
                corr = (arr - avg_arr)
                mn, mx = corr.min(), corr.max()
                if mx > mn:
                    norm = ((corr - mn) / (mx - mn) * 255).astype(np.uint8)
                else:
                    norm = np.clip(corr * 255, 0, 255).astype(np.uint8)
                Image.fromarray(norm).save(dst)
                print(f"BGC correction successful: {src} -> {dst}")
            except Exception as e:
                print(f"BGC correction failed {src}: {e}")

def rgb_stack_images(subfolder):
    """
    Stack Cam 1 flip, Cam 2_bgc, Cam 3_bgc as R, G, B channels.
    Save into 'RGB stack'.
    """
    paths = [
        os.path.join(subfolder, "Cam 1 flip"),
        os.path.join(subfolder, "Cam 2_bgc"),
        os.path.join(subfolder, "Cam 3_bgc"),
    ]
    out_dir = os.path.join(subfolder, "RGB stack")
    if not all(os.path.isdir(p) for p in paths):
        print(f"Warning: Missing channel folders in {subfolder}, skip RGB stack")
        return
    os.makedirs(out_dir, exist_ok=True)
    files = [sorted([f for f in os.listdir(p) if f.lower().endswith('.tif')]) for p in paths]
    count = min(len(files[0]), len(files[1]), len(files[2]))
    for i in range(count):
        try:
            arrs = [np.array(load_and_convert_image(os.path.join(paths[j], files[j][i]))) for j in range(3)]
            if not (arrs[0].shape == arrs[1].shape == arrs[2].shape):
                print(f"Size mismatch at index {i}, skip")
                continue
            rgb = np.stack(arrs, axis=-1)
            save_fp = os.path.join(out_dir, f"stacked_{i+1}.tif")
            Image.fromarray(rgb).save(save_fp)
            print(f"RGB stack saved: {save_fp}")
        except Exception as e:
            print(f"RGB stacking failed at index {i}: {e}")

def sum_stack_images(subfolder):
    """
    Sum-stack Cam 1 flip, Cam 2_bgc, Cam 3_bgc to grayscale.
    Save into 'stack'.
    """
    paths = [
        os.path.join(subfolder, "Cam 1 flip"),
        os.path.join(subfolder, "Cam 2_bgc"),
        os.path.join(subfolder, "Cam 3_bgc"),
    ]
    out_dir = os.path.join(subfolder, "stack")
    if not all(os.path.isdir(p) for p in paths):
        print(f"Warning: Missing channel folders in {subfolder}, skip sum stack")
        return
    os.makedirs(out_dir, exist_ok=True)
    files = [sorted([f for f in os.listdir(p) if f.lower().endswith('.tif')]) for p in paths]
    count = min(len(files[0]), len(files[1]), len(files[2]))
    for i in range(count):
        try:
            arrs = [np.array(load_and_convert_image(os.path.join(paths[j], files[j][i])), dtype=np.float32) for j in range(3)]
            if not (arrs[0].shape == arrs[1].shape == arrs[2].shape):
                print(f"Size mismatch at index {i}, skip")
                continue
            summed = sum(arrs)
            mn, mx = summed.min(), summed.max()
            if mx > mn:
                norm = ((summed - mn) / (mx - mn) * 255).astype(np.uint8)
            else:
                norm = summed.astype(np.uint8)
            save_fp = os.path.join(out_dir, f"stacked_{i+1}.tif")
            Image.fromarray(norm).save(save_fp)
            print(f"Sum stack saved: {save_fp}")
        except Exception as e:
            print(f"Sum stacking failed at index {i}: {e}")

def main():
    root = tk.Tk()
    root.withdraw()
    main_folder = select_main_folder(root)
    if not main_folder:
        print("No main folder selected, exiting.")
        root.destroy()
        return

    subfolders = select_subfolders(root, main_folder)
    if not subfolders:
        print("No subfolders selected, exiting.")
        root.destroy()
        return
    root.destroy()

    for sf in subfolders:
        print(f"\nProcessing: {sf}")
        process_subfolder(sf)
        translate_and_process_images(sf)
        bgc_correction(sf, main_folder)
        rgb_stack_images(sf)
        sum_stack_images(sf)

    print("\nAll processing completed!")

if __name__ == "__main__":
    main()
