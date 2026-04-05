import os
import shutil
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog


def pick_folder(title: str) -> str | None:
    path = filedialog.askdirectory(title=title)
    return path if path else None


def parse_suffixes(raw: str) -> list[str]:
    """Parse suffixes separated by spaces or commas and keep input order."""
    parts = [part.strip() for part in raw.replace(",", " ").split()]
    cleaned: list[str] = []

    for part in parts:
        token = part.lower()
        for extension in (".tif", ".tiff"):
            if token.endswith(extension):
                token = token[: -len(extension)]
        if token.startswith("."):
            token = token[1:]
        if token:
            cleaned.append(token)

    seen = set()
    ordered = []
    for suffix in cleaned:
        if suffix not in seen:
            seen.add(suffix)
            ordered.append(suffix)
    return ordered


def matches_suffix(name_lower: str, suffixes: list[str]) -> bool:
    return any(
        name_lower.endswith(f"{suffix}.tif") or name_lower.endswith(f"{suffix}.tiff")
        for suffix in suffixes
    )


def safe_copy(src: str, dst_dir: str) -> str:
    os.makedirs(dst_dir, exist_ok=True)
    base = os.path.basename(src)
    name, ext = os.path.splitext(base)
    out_path = os.path.join(dst_dir, base)
    if not os.path.exists(out_path):
        shutil.copy2(src, out_path)
        return out_path

    index = 1
    while True:
        candidate = os.path.join(dst_dir, f"{name}_{index}{ext}")
        if not os.path.exists(candidate):
            shutil.copy2(src, candidate)
            return candidate
        index += 1


def main() -> None:
    root = tk.Tk()
    root.withdraw()

    src_dir = pick_folder("Select the source folder (containing the .tif/.tiff files to copy)")
    if not src_dir:
        messagebox.showwarning("Notice", "No source folder was selected. Cancelled.")
        return

    dst_dir = pick_folder("Select the destination folder")
    if not dst_dir:
        messagebox.showwarning("Notice", "No destination folder was selected. Cancelled.")
        return

    default_suffix = "00300 01300 02300 03300 04300 05300 06300 07300 08300 09300 10300"
    raw = simpledialog.askstring(
        "Suffix input",
        f"Enter the suffix numbers to match (separated by spaces or commas):\nExample: {default_suffix}",
        initialvalue=default_suffix,
        parent=root,
    )
    if raw is None:
        messagebox.showwarning("Notice", "No suffixes were entered. Cancelled.")
        return

    suffixes = parse_suffixes(raw)
    if not suffixes:
        messagebox.showwarning("Notice", "No valid suffixes were parsed. Cancelled.")
        return

    recursive = messagebox.askyesno(
        "Recursive mode",
        "Process subfolders recursively?\nYes: traverse all subfolders\nNo: process only the current folder",
        parent=root,
    )

    copied = 0
    checked = 0

    if recursive:
        for dirpath, _, files in os.walk(src_dir):
            for file_name in files:
                file_name_lower = file_name.lower()
                if file_name_lower.endswith((".tif", ".tiff")):
                    checked += 1
                    if matches_suffix(file_name_lower, suffixes):
                        src_path = os.path.join(dirpath, file_name)
                        out_path = safe_copy(src_path, dst_dir)
                        copied += 1
                        print(f"Copied: {src_path} -> {out_path}")
    else:
        for file_name in os.listdir(src_dir):
            file_name_lower = file_name.lower()
            src_path = os.path.join(src_dir, file_name)
            if os.path.isfile(src_path) and file_name_lower.endswith((".tif", ".tiff")):
                checked += 1
                if matches_suffix(file_name_lower, suffixes):
                    out_path = safe_copy(src_path, dst_dir)
                    copied += 1
                    print(f"Copied: {src_path} -> {out_path}")

    message = (
        f"Scan complete.\n"
        f"Match rule: file name ends with [{' ,'.join(suffixes)}] + .tif/.tiff\n"
        f"Checked {checked} TIFF files and copied {copied} files to:\n{dst_dir}"
    )
    messagebox.showinfo("Done", message)


if __name__ == "__main__":
    main()
