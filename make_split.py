"""Write the train, validation and test file lists to splits/.

Training images are exactly the 800 that main.ipynb used: sorted file names,
then train_test_split(test_size=0.2, random_state=42). Its other 200 are cut
into 100 validation and 100 test images with a fixed seed.
"""

from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from segment.data import IMAGE_DIR, SPLIT_DIR

NOTEBOOK_SEED = 42
HOLDOUT_SEED = 0


def make_split(names: list[str]) -> dict[str, list[str]]:
    train, holdout = train_test_split(sorted(names), test_size=0.2, random_state=NOTEBOOK_SEED)
    order = np.random.RandomState(HOLDOUT_SEED).permutation(len(holdout))
    half = len(holdout) // 2
    return {
        "train": sorted(train),
        "val": sorted(holdout[i] for i in order[:half]),
        "test": sorted(holdout[i] for i in order[half:]),
    }


def main() -> None:
    names = [path.name for path in Path(IMAGE_DIR).glob("*.png")]
    Path(SPLIT_DIR).mkdir(exist_ok=True)
    for split, files in make_split(names).items():
        (SPLIT_DIR / f"{split}.txt").write_text("\n".join(files) + "\n")
        print(split, len(files))


if __name__ == "__main__":
    main()
