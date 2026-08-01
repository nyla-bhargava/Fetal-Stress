"""
Usage (in Colab / your environment with the CTU-UHB WFDB files downloaded):

    python run.py --data_dir /path/to/ctu-uhb-ctgdb-1.0.0 \
                   --window_minutes 60 --ph_threshold 7.15 --n_folds 5

Requires: torch, timm, pywt, wfdb, scikit-learn, pillow, numpy
    pip install torch timm PyWavelets wfdb scikit-learn pillow numpy
"""
import argparse
from pathlib import Path

from ctg_vlm.data import load_dataset
from ctg_vlm.train import run_kfold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="dir containing CTU-UHB .hea/.dat files")
    ap.add_argument("--window_minutes", type=float, default=60.0)
    ap.add_argument("--ph_threshold", type=float, default=7.15)
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--ssl_epochs", type=int, default=30)
    ap.add_argument("--ft_epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=16)
    args = ap.parse_args()

    record_ids = sorted(p.stem for p in Path(args.data_dir).glob("*.hea"))
    print(f"Found {len(record_ids)} records in {args.data_dir}")

    records = load_dataset(
        args.data_dir, record_ids,
        window_minutes=args.window_minutes, ph_threshold=args.ph_threshold,
    )
    print(f"{len(records)} records have usable pH labels "
          f"(positive rate {sum(r.label for r in records) / len(records):.3f})")

    run_kfold(
        records, n_folds=args.n_folds,
        ssl_epochs=args.ssl_epochs, ft_epochs=args.ft_epochs, batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
