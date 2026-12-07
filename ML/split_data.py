import random
import shutil
from pathlib import Path

# Configuration
RAW_DIR = Path("raw_data")
DATASET_DIR = Path("dataset")
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SEED = 42

# Split ratios (70% train / 15% validation / 15% test)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15


def split_data():
  if not RAW_DIR.exists():
    raise FileNotFoundError(
        f"'{RAW_DIR}' not found. Make sure you run this inside the ML folder."
    )

  # Wipe existing dataset folder so old classes (like Monstera) are completely removed
  if DATASET_DIR.exists():
    shutil.rmtree(DATASET_DIR)

  random.seed(SEED)
  class_dirs = sorted([d for d in RAW_DIR.iterdir() if d.is_dir()])

  if not class_dirs:
    raise RuntimeError(f"No class folders found inside '{RAW_DIR}'.")

  print(f"{'Class':<34} | {'Total':<6} | {'Train':<6} | {'Val':<6} | {'Test':<6}")
  print("-" * 70)

  for class_dir in class_dirs:
    images = sorted([
        f
        for f in class_dir.iterdir()
        if f.is_file() and f.suffix.lower() in VALID_EXTENSIONS
    ])
    random.shuffle(images)

    total = len(images)
    train_end = int(total * TRAIN_RATIO)
    val_end = train_end + int(total * VAL_RATIO)

    splits = {
        "train": images[:train_end],
        "validation": images[train_end:val_end],
        "test": images[val_end:],
    }

    for split_name, files in splits.items():
      target_dir = DATASET_DIR / split_name / class_dir.name
      target_dir.mkdir(parents=True, exist_ok=True)
      for file_path in files:
        shutil.copy2(file_path, target_dir / file_path.name)

    print(
        f"{class_dir.name:<34} | {total:<6} | {len(splits['train']):<6} |"
        f" {len(splits['validation']):<6} | {len(splits['test']):<6}"
    )

  print("\nDataset successfully built at:", DATASET_DIR.resolve())


if __name__ == "__main__":
  split_data()