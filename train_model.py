
"""Train a five-label 1D CNN using patient-separated PTB-XL folds."""

import argparse
import ast
import time
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import wfdb

from ecg_model import ECGNet, CLASSES, prepare_ecg

BASE = "https://physionet.org/files/ptb-xl/1.0.3"


def get_metadata(cache):
    cache.mkdir(parents=True, exist_ok=True)

    for name in ("ptbxl_database.csv", "scp_statements.csv"):
        path = cache / name

        if not path.exists():
            print(f"Downloading {name}", flush=True)
            urlretrieve(f"{BASE}/{name}", path)

    db = pd.read_csv(cache / "ptbxl_database.csv")
    scp = pd.read_csv(
        cache / "scp_statements.csv",
        index_col=0
    )

    labels = []

    for raw in db["scp_codes"]:
        codes = ast.literal_eval(raw)

        diagnostic_classes = {
            str(scp.loc[code, "diagnostic_class"])
            for code in codes
            if code in scp.index
            and pd.notna(
                scp.loc[code, "diagnostic_class"]
            )
        }

        labels.append(
            np.array(
                [int(c in diagnostic_classes) for c in CLASSES],
                dtype=np.float32
            )
        )

    db["labels"] = labels
    return db


def download_record(row, cache):
    """Download or load a PTB-XL ECG using the verified WFDB path."""

    relative_path = str(row["filename_lr"]).replace("\\", "/")

    folder, record_name = relative_path.rsplit("/", 1)

    local_stem = cache / relative_path

    local_stem.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    header = Path(str(local_stem) + ".hea")
    data = Path(str(local_stem) + ".dat")

    # Reuse a previously downloaded complete recording.
    if header.exists() and data.exists():
        try:
            rec = wfdb.rdrecord(str(local_stem))

            return prepare_ecg(
                rec.p_signal,
                rec.fs,
                list(rec.sig_name)
            )

        except Exception:
            # Remove corrupted cached files.
            header.unlink(missing_ok=True)
            data.unlink(missing_ok=True)

    # Correct PhysioNet path:
    # pn_dir includes records100/00000 etc.
    remote_dir = f"ptb-xl/1.0.3/{folder}"

    # Download header and signal files to local cache.
    for extension in (".hea", ".dat"):
        destination = Path(
            str(local_stem) + extension
        )

        url = (
            f"{BASE}/{folder}/"
            f"{record_name}{extension}"
        )

        if not destination.exists():
            temp = Path(str(destination) + ".part")

            try:
                urlretrieve(url, temp)
                temp.replace(destination)

            except Exception:
                temp.unlink(missing_ok=True)
                raise

    try:
        rec = wfdb.rdrecord(str(local_stem))

    except Exception:
        # Fallback to the verified remote WFDB method.
        rec = wfdb.rdrecord(
            record_name,
            pn_dir=remote_dir
        )

    return prepare_ecg(
        rec.p_signal,
        rec.fs,
        list(rec.sig_name)
    )


class ECGDataset(Dataset):

    def __init__(self, rows, cache):
        self.rows = rows.reset_index(drop=True)
        self.cache = cache

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]

        x = download_record(row, self.cache)

        y = np.array(
            row["labels"],
            dtype=np.float32,
            copy=True
        )

        return (
            torch.from_numpy(x),
            torch.from_numpy(y)
        )


def evaluate(model, loader, device):
    from sklearn.metrics import roc_auc_score, f1_score

    model.eval()

    probabilities = []
    ground_truth = []
    losses = []

    loss_fn = torch.nn.BCEWithLogitsLoss()

    with torch.no_grad():

        for x, y in loader:
            x = x.to(device)
            y = y.to(device)

            logits = model(x)

            loss = loss_fn(logits, y)
            losses.append(loss.item())

            probabilities.append(
                torch.sigmoid(logits).cpu().numpy()
            )

            ground_truth.append(
                y.cpu().numpy()
            )

    p = np.concatenate(probabilities)
    y = np.concatenate(ground_truth)

    aurocs = []

    for i in range(len(CLASSES)):

        if len(np.unique(y[:, i])) == 2:
            score = roc_auc_score(
                y[:, i],
                p[:, i]
            )
            aurocs.append(float(score))

    macro_f1 = f1_score(
        y,
        (p >= 0.5).astype(int),
        average="macro",
        zero_division=0
    )

    metrics = {
        "loss": float(np.mean(losses)),
        "macro_auroc": (
            float(np.mean(aurocs))
            if aurocs else None
        ),
        "macro_f1_at_0_5": float(macro_f1)
    }

    return metrics, p, y


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max-train",
        type=int,
        default=2500
    )

    parser.add_argument(
        "--max-val",
        type=int,
        default=500
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=8
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--cache",
        default="ptbxl_cache"
    )

    parser.add_argument(
        "--output",
        default="models/ecg_classifier.pt"
    )

    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)

    cache = Path(args.cache)

    db = get_metadata(cache)

    # Official PTB-XL patient-separated folds.
    train = db.loc[
        db["strat_fold"] <= 8
    ].sample(frac=1, random_state=42)

    val = db.loc[
        db["strat_fold"] == 9
    ].sample(frac=1, random_state=42)

    if args.max_train > 0:
        train = train.head(args.max_train)

    if args.max_val > 0:
        val = val.head(args.max_val)

    print(
        f"Training records: {len(train)}; "
        f"validation records: {len(val)}",
        flush=True
    )

    print(
        "Test fold 10 is reserved.",
        flush=True
    )

    def prefetch(rows):
        good = []

        for n, (_, row) in enumerate(
            rows.iterrows(), 1
        ):

            try:
                download_record(row, cache)
                good.append(row)

            except Exception as error:
                print(
                    f"Skipping ECG {row.ecg_id}: {error}",
                    flush=True
                )

            if n % 25 == 0:
                print(
                    f"Checked {n}/{len(rows)} recordings",
                    flush=True
                )

        return pd.DataFrame(good)

    print("Preparing training ECGs...", flush=True)
    train = prefetch(train)

    print("Preparing validation ECGs...", flush=True)
    val = prefetch(val)

    if len(train) < 50 or len(val) < 20:
        raise RuntimeError(
            "Too few usable ECG recordings. "
            "Check download errors above."
        )

    train_loader = DataLoader(
        ECGDataset(train, cache),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        ECGDataset(val, cache),
        batch_size=args.batch_size,
        num_workers=0
    )

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Training device: {device}", flush=True)

    model = ECGNet().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    loss_fn = torch.nn.BCEWithLogitsLoss()

    best_loss = float("inf")

    output = Path(args.output)
    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    for epoch in range(args.epochs):

        start = time.time()

        model.train()
        total_loss = 0.0

        for x, y in train_loader:

            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            logits = model(x)
            loss = loss_fn(logits, y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        metrics, _, _ = evaluate(
            model,
            val_loader,
            device
        )

        average_loss = (
            total_loss / len(train_loader)
        )

        elapsed = time.time() - start

        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"train_loss={average_loss:.4f} | "
            f"validation={metrics} | "
            f"time={elapsed:.1f}s",
            flush=True
        )

        if metrics["loss"] < best_loss:

            best_loss = metrics["loss"]

            torch.save(
                {
                    "state_dict": {
                        k: v.cpu()
                        for k, v in model.state_dict().items()
                    },
                    "classes": CLASSES,
                    "sampling_rate": 100,
                    "validation_metrics": metrics,
                    "training_records": len(train),
                    "validation_records": len(val),
                    "thresholds": [0.5] * len(CLASSES),
                    "model_type": "ECGNet-1D-CNN"
                },
                output
            )

            print(
                f"Saved best checkpoint: {output}",
                flush=True
            )

    print(
        f"Training completed. Model saved to {output}",
        flush=True
    )

    print(
        "Warning: Model scores are uncalibrated "
        "and not suitable for clinical diagnosis.",
        flush=True
    )


if __name__ == "__main__":
    main()
