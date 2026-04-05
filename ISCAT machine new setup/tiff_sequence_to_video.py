import glob
import os
import re
from tkinter import Tk, filedialog

import cv2


def natural_key(string: str) -> list[object]:
    """Sort strings naturally so frame2 comes before frame10."""
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r"(\d+)", string)]


def create_video_from_tif() -> None:
    root = Tk()
    root.withdraw()

    folder_path = filedialog.askdirectory(title="Select a folder that contains .tif files")
    if not folder_path:
        print("No folder was selected. Exiting.")
        return

    tif_files = glob.glob(os.path.join(folder_path, "*.tif"))
    tif_files.sort(key=natural_key)
    if not tif_files:
        print("The selected folder contains no .tif files. Exiting.")
        return

    first_frame = cv2.imread(tif_files[0])
    if first_frame is None:
        print("The first image could not be read.")
        return

    height, width, _ = first_frame.shape
    output_video = os.path.join(folder_path, "output_video.mp4")
    video_writer = cv2.VideoWriter(
        output_video,
        cv2.VideoWriter_fourcc(*"mp4v"),
        20.0,
        (width, height),
    )

    for tif_file in tif_files:
        frame = cv2.imread(tif_file)
        if frame is None:
            print(f"Unable to read image: {tif_file}. Skipping.")
            continue
        if frame.shape[:2] != (height, width):
            frame = cv2.resize(frame, (width, height))
        video_writer.write(frame)

    video_writer.release()
    print(f"Video generated and saved to: {output_video}")


if __name__ == "__main__":
    create_video_from_tif()
