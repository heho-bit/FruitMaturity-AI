
from pathlib import Path

# Lokasi dataset
DATASET_DIR = Path("dataset")

extensions = {".jpg", ".jpeg", ".png", ".webp"}

total_gambar = 0

for split in ["train", "valid", "test"]:
    folder = DATASET_DIR / split

    print(f"\n===== {split.upper()} =====")

    if not folder.exists():
        print("Folder tidak ditemukan!")
        continue

    total_split = 0

    for kelas in sorted(folder.iterdir()):
        if kelas.is_dir():
            gambar = [
                f for f in kelas.rglob("*")
                if f.suffix.lower() in extensions
            ]

            jumlah = len(gambar)
            total_split += jumlah

            print(f"{kelas.name}: {jumlah} gambar")

    print(f"Total {split}: {total_split}")
    total_gambar += total_split

print("\n======================")
print("TOTAL GAMBAR:", total_gambar)
