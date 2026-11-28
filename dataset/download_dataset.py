"""Download the UCI Parkinsons voice dataset into this directory."""

import argparse
import csv
import io
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen


DATASET_URL = "https://archive.ics.uci.edu/static/public/174/parkinsons.zip"
DATASET_FILENAME = "parkinsons.data"
MAX_ARCHIVE_SIZE = 5 * 1024 * 1024
DEFAULT_OUTPUT = Path(__file__).resolve().parent / DATASET_FILENAME


def validate_dataset(data: bytes) -> None:
    text = data.decode("utf-8-sig")
    rows = csv.reader(io.StringIO(text))
    header = next(rows, None)
    if header is None:
        raise ValueError("The downloaded dataset is empty.")

    normalized_header = [column.strip().lower() for column in header]
    required_columns = {"name", "status"}
    if not required_columns.issubset(normalized_header):
        raise ValueError("The dataset is missing the required name/status columns.")

    status_index = normalized_header.index("status")
    row_count = 0
    for row in rows:
        if not row:
            continue
        if len(row) <= status_index or row[status_index].strip() not in {"0", "1"}:
            raise ValueError("The dataset contains a row with an invalid status value.")
        row_count += 1

    if row_count == 0:
        raise ValueError("The dataset contains no records.")


def download_dataset(output_path: Path, force: bool = False) -> None:
    if output_path.exists() and not force:
        validate_dataset(output_path.read_bytes())
        print(f"Dataset already exists and passed validation: {output_path}")
        return

    request = Request(
        DATASET_URL,
        headers={"User-Agent": "ParkinsonCare-AI educational project"},
    )
    with urlopen(request, timeout=30) as response:
        archive_bytes = response.read(MAX_ARCHIVE_SIZE + 1)

    if len(archive_bytes) > MAX_ARCHIVE_SIZE:
        raise ValueError("The downloaded archive is larger than the allowed size.")

    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        member_name = next(
            (
                name
                for name in archive.namelist()
                if Path(name).name == DATASET_FILENAME
            ),
            None,
        )
        if member_name is None:
            raise ValueError(f"{DATASET_FILENAME} was not found in the UCI archive.")
        dataset_bytes = archive.read(member_name)

    validate_dataset(dataset_bytes)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary_path.write_bytes(dataset_bytes)
    temporary_path.replace(output_path)
    print(f"Downloaded and validated UCI dataset: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Dataset output path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace the existing dataset file.",
    )
    args = parser.parse_args()
    download_dataset(args.output, force=args.force)


if __name__ == "__main__":
    main()
