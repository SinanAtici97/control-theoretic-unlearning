import os
import shutil
import random

random.seed(42)

# Paths
BASE_DIR = os.environ.get('AERIAL_BASE_DIR', os.path.dirname(os.path.abspath(__file__)))
RAW_DATA = os.path.join(BASE_DIR, 'aerial_data')  # raw data: AIRPLANE, DRONE, HELICOPTER
CLEAN_DATA = os.path.join(BASE_DIR, 'aerial_data_split')  # output: split dataset

CLASSES = ['airplane', 'drone', 'helicopter']  # lower-case class names
RAW_CLASSES = ['AIRPLANE', 'DRONE', 'HELICOPTER']  # raw folder names

SPLIT = {'train': 0.70, 'val': 0.15, 'test': 0.15}

def main():
    # ============================================
    # 1. Collect all images
    # ============================================
    print("="*60)
    print("1. COLLECTING IMAGES")
    print("="*60)

    all_images = {}
    for raw_cls, clean_cls in zip(RAW_CLASSES, CLASSES):
        src_dir = os.path.join(RAW_DATA, raw_cls)
        if not os.path.exists(src_dir):
            print(f"WARNING: {src_dir} not found!")
            continue

        files = [f for f in os.listdir(src_dir) if f.lower().endswith(('.png','.jpg','.jpeg'))]
        all_images[clean_cls] = [os.path.join(src_dir, f) for f in files]
        print(f"  {clean_cls}: {len(files)} images")

    total = sum(len(v) for v in all_images.values())
    print(f"  TOTAL: {total}")

    # ============================================
    # 2. Stratified split + overlap check
    # ============================================
    print("\n" + "="*60)
    print("2. STRATIFIED SPLIT")
    print("="*60)

    split_map = {}  # split_map[cls] = {'train': [...], 'val': [...], 'test': [...]}

    for cls in CLASSES:
        images = all_images[cls]
        random.shuffle(images)
        n = len(images)
        n_train = int(n * SPLIT['train'])
        n_val = int(n * SPLIT['val'])

        split_map[cls] = {
            'train': images[:n_train],
            'val': images[n_train:n_train + n_val],
            'test': images[n_train + n_val:]
        }

        # Overlap check (by file name)
        names = {}
        for s in ['train', 'val', 'test']:
            names[s] = set(os.path.basename(p) for p in split_map[cls][s])

        overlaps = []
        if names['train'] & names['val']: overlaps.append('train∩val')
        if names['train'] & names['test']: overlaps.append('train∩test')
        if names['val'] & names['test']: overlaps.append('val∩test')

        status = "OK (disjoint)" if not overlaps else f"WARNING: {overlaps}"
        print(f"  {cls}: train={n_train}, val={n_val}, test={n - n_train - n_val} -> {status}")

    # ============================================
    # 3. Copy files to the split folders
    # ============================================
    print("\n" + "="*60)
    print("3. COPYING FILES")
    print("="*60)

    for split in ['train', 'val', 'test']:
        for cls in CLASSES:
            dst_dir = os.path.join(CLEAN_DATA, split, cls)
            os.makedirs(dst_dir, exist_ok=True)

            for src_path in split_map[cls][split]:
                dst_path = os.path.join(dst_dir, os.path.basename(src_path))
                shutil.copy2(src_path, dst_path)

        print(f"  ✓ {split} copied")

    # ============================================
    # 4. Final summary
    # ============================================
    print("\n" + "="*60)
    print("4. FINAL SUMMARY")
    print("="*60)

    for split in ['train', 'val', 'test']:
        print(f"\n  {split.upper()}:")
        t = 0
        for cls in CLASSES:
            path = os.path.join(CLEAN_DATA, split, cls)
            count = len([f for f in os.listdir(path) if f.endswith(('.png','.jpg','.jpeg'))])
            print(f"    {cls}: {count}")
            t += count
        print(f"    TOTAL: {t}")

    print(f"\nOutput dataset: {CLEAN_DATA}")
    print("Splits are disjoint at the file level (byte-identical duplicates across splits are analysed separately; see the paper, Section 4.10)")


if __name__ == '__main__':
    main()
