import os
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import tkinter as tk
from tkinter import filedialog


def select_main_folder(root: tk.Tk) -> str:
    return filedialog.askdirectory(
        initialdir=r"C:\Users\devon\Desktop\machine\new setup",
        title="Select the main folder",
        parent=root,
    )


def average_tif_files_in_subfolders(main_folder: str) -> None:
    main_path = Path(main_folder)
    subfolders = [path for path in main_path.iterdir() if path.is_dir()]

    for subfolder in subfolders:
        tif_files = sorted(
            [path for path in subfolder.iterdir() if path.suffix.lower() in {".tif", ".tiff"}]
        )

        if not tif_files:
            print(f"No TIFF files were found in {subfolder}.")
            continue

        image_sum = None
        first_dtype = None

        for tif_path in tif_files:
            image = imageio.imread(tif_path)
            if image_sum is None:
                first_dtype = image.dtype
                image_sum = np.zeros_like(image, dtype=np.float64)
            image_sum += image

        average_image = image_sum / len(tif_files)
        if np.issubdtype(first_dtype, np.integer):
            info = np.iinfo(first_dtype)
            average_image = np.clip(average_image, info.min, info.max).astype(first_dtype)
        else:
            average_image = average_image.astype(np.float32)

        output_path = main_path / f"{subfolder.name}_average.tif"
        imageio.imwrite(output_path, average_image)
        print(f"Saved the averaged image to: {output_path}")


if __name__ == "__main__":
    root = tk.Tk()
    root.withdraw()
    selected_folder = select_main_folder(root)
    if selected_folder:
        average_tif_files_in_subfolders(selected_folder)
    else:
        print("No folder was selected.")
