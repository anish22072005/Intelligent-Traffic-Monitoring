
import os
import csv
from collections import Counter

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

CSV_PATH = os.path.join(
    BASE_DIR,
    "output",
    "violation_report.csv"
)

if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(
        f"Violation report not found: {CSV_PATH}"
    )

with open(
    CSV_PATH,
    "r",
    newline="",
    encoding="utf-8"
) as file:

    reader = csv.DictReader(file)

    if not reader.fieldnames:
        raise ValueError("CSV has no header.")

    rows = list(reader)

if not rows:
    print("No violation records found.")
    raise SystemExit(0)

print("\n======================================")
print("DUPLICATE EVENT ANALYSIS")
print("======================================")

print(f"Total violation records: {len(rows)}")

possible_id_columns = [
    "Vehicle_ID",
    "Tracking_ID",
    "tracking_id",
    "Track_ID",
    "track_id"
]

id_column = next(
    (
        column for column in possible_id_columns
        if column in reader.fieldnames
    ),
    None
)

if id_column is None:
    print("Available CSV columns:", reader.fieldnames)
    raise ValueError(
        "Could not identify vehicle tracking ID column."
    )

vehicle_ids = []

for row in rows:

    vehicle_id = row.get(id_column)

    if vehicle_id:
        vehicle_ids.append(vehicle_id.strip())

counts = Counter(vehicle_ids)

duplicates = {
    vehicle_id: count
    for vehicle_id, count in counts.items()
    if count > 1
}

unique_events = len(vehicle_ids) - sum(
    count - 1 for count in counts.values()
)

print(f"Unique vehicle IDs: {len(counts)}")
print(f"Repeated vehicle IDs: {len(duplicates)}")

if duplicates:

    print("\nRepeated IDs found:")

    for vehicle_id, count in duplicates.items():

        print(
            f"Vehicle ID {vehicle_id}: "
            f"{count} records"
        )

else:

    print("\nNo repeated vehicle IDs found.")

print("--------------------------------------")

print(
    f"Records after ID-based deduplication: "
    f"{unique_events}"
)

print("--------------------------------------")

print(
    "NOTE: This is a CSV-level diagnostic only. "
    "It cannot prove duplicate prevention in MongoDB "
    "or across separate video-processing runs."
)

print("======================================")
