import os
import shutil
from tkinter import filedialog, Tk

def select_folders():
    root = Tk()
    root.withdraw()
    source_folder = filedialog.askdirectory(title='Select the input root folder', initialdir=r"C:\Users\devon\Desktop\machine\Hela 40nm AuNP")
    destination_folder = filedialog.askdirectory(title='Select the output root folder', initialdir=r"C:\Users\devon\Desktop\machine\machine\11.20")
    return source_folder, destination_folder

def copy_cam_files(source_folder, destination_folder):
    for subdir in sorted(os.listdir(source_folder), key=lambda x: int(x)):
        current_path = os.path.join(source_folder, subdir)
        if os.path.isdir(current_path):
            # Legacy experiment note retained during repository cleanup.
            for cam in ["Cam 1", "Cam 2", "Cam 3"]:
                cam_source_path = os.path.join(current_path, cam)
                cam_destination_path = os.path.join(destination_folder, cam)
                if os.path.exists(cam_source_path):
                    if not os.path.exists(cam_destination_path):
                        os.makedirs(cam_destination_path)
                    # Legacy experiment note retained during repository cleanup.
                    tif_files = [file for file in os.listdir(cam_source_path) if file.endswith('.tif')]
                    # Legacy experiment note retained during repository cleanup.
                    for i, file in enumerate(tif_files):
                        if (i + 1) % 2 == 0:
                        #if (i + 1 - 4) % 10 == 0 and i + 1 >= 4:
                            src_file = os.path.join(cam_source_path, file)
                            # Legacy experiment note retained during repository cleanup.
                            new_file_name = f"{os.path.splitext(file)[0]}_{subdir}_{i + 1}.tif"
                            dest_file = os.path.join(cam_destination_path, new_file_name)
                            shutil.copy2(src_file, dest_file)
                            print(f"Copied file {file} from {src_file} to {dest_file}")

def main():
    source_folder, destination_folder = select_folders()
    copy_cam_files(source_folder, destination_folder)

if __name__ == "__main__":
    main()
