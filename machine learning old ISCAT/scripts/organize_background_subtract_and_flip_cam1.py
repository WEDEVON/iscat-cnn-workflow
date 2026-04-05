import os
import numpy as np
from PIL import Image
from tkinter import filedialog, Tk

def select_folders():
    root = Tk()
    root.withdraw()
    source_folder = filedialog.askdirectory(title='Select the input root folder',
                                            initialdir=r"C:\Users\devon\Desktop\machine\Hela 40nm AuNP")
    destination_folder = filedialog.askdirectory(title='Select the output root folder',
                                                 initialdir=r"C:\Users\devon\Desktop\machine\Hela 40nm AuNP")
    return source_folder, destination_folder

def background_subtraction_with_flip(source_folder, destination_folder):
    for subdir in sorted(os.listdir(source_folder), key=lambda x: int(x)):
        current_path = os.path.join(source_folder, subdir)
        if os.path.isdir(current_path):
            # Legacy experiment note retained during repository cleanup.
            for cam in ["Cam 1", "Cam 2", "Cam 3"]:
                cam_source_path = os.path.join(current_path, cam)
                cam_destination_path = os.path.join(destination_folder, subdir, cam)
                if os.path.exists(cam_source_path):
                    if not os.path.exists(cam_destination_path):
                        os.makedirs(cam_destination_path)

                    # Legacy experiment note retained during repository cleanup.
                    tiff_files = sorted([f for f in os.listdir(cam_source_path) if f.endswith('.tif')])

                    # Legacy experiment note retained during repository cleanup.
                    for i in range(1, len(tiff_files)):
                        previous_file = os.path.join(cam_source_path, tiff_files[i - 1])
                        current_file = os.path.join(cam_source_path, tiff_files[i])

                        with Image.open(current_file) as img_current, Image.open(previous_file) as img_previous:
                            # Legacy experiment note retained during repository cleanup.
                            img_current_np = np.array(img_current)
                            img_previous_np = np.array(img_previous)

                            # Legacy experiment note retained during repository cleanup.
                            if cam == "Cam 1":
                                img_current_np = np.fliplr(img_current_np)
                                img_previous_np = np.fliplr(img_previous_np)

                            # Legacy experiment note retained during repository cleanup.
                            subtracted_np = img_current_np.astype(np.int32) - img_previous_np.astype(np.int32)
                            subtracted_np = np.clip(subtracted_np, 0, 255)

                            # Legacy experiment note retained during repository cleanup.
                            subtracted_img = Image.fromarray(subtracted_np.astype(np.uint8))
                            output_file = os.path.join(cam_destination_path, f"subtracted_{i:03d}.tif")
                            subtracted_img.save(output_file)

                            print(f"Saved file: {output_file}, produced from {current_file} minus {previous_file}")

def main():
    source_folder, destination_folder = select_folders()
    background_subtraction_with_flip(source_folder, destination_folder)

if __name__ == "__main__":
    main()
