
import os
import csv
import math
from statistics import mean

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

INPUT_CSV = os.path.join(
    BASE_DIR,
    "output",
    "vehicle_speed_report.csv"
)

OUTPUT_CSV = os.path.join(
    BASE_DIR,
    "output",
    "video_speed_validation_report.csv"
)


if not os.path.exists(INPUT_CSV):
    raise FileNotFoundError(
        f"Speed report not found: {INPUT_CSV}"
    )

with open(
    INPUT_CSV,
    "r",
    newline="",
    encoding="utf-8"
) as file:

    reader = csv.DictReader(file)

    required_columns = [
        "Camera_ID",
        "Vehicle_ID",
        "Vehicle_Class",
        "Line_A_Time",
        "Line_B_Time",
        "Time_Taken",
        "Distance_Meters",
        "Direction",
        "Speed_KMH"
    ]

    if not reader.fieldnames:
        raise ValueError("CSV has no header.")

    missing = [
        column for column in required_columns
        if column not in reader.fieldnames
    ]

    if missing:
        raise ValueError(
            f"Missing CSV columns: {missing}"
        )

    rows = list(reader)

if not rows:
    raise ValueError(
        "No speed records found in CSV."
    )


results = []

passed = 0
failed = 0

speed_errors = []

print("\n======================================")
print("VIDEO SPEED VALIDATION")
print("======================================")

for row in rows:

    try:

        vehicle_id = row["Vehicle_ID"]
        vehicle_class = row["Vehicle_Class"]

        line_a = float(row["Line_A_Time"])
        line_b = float(row["Line_B_Time"])

        recorded_time = float(row["Time_Taken"])

        distance = float(row["Distance_Meters"])

        recorded_speed = float(row["Speed_KMH"])

        calculated_time = abs(
            line_b - line_a
        )

        if calculated_time <= 0:
            raise ValueError(
                "Invalid line crossing timestamps."
            )

        if distance <= 0:
            raise ValueError(
                "Invalid distance."
            )

        recalculated_speed = (
            distance / calculated_time
        ) * 3.6

        time_difference = abs(
            calculated_time - recorded_time
        )

        speed_difference = abs(
            recalculated_speed - recorded_speed
        )

        is_valid = (
            math.isclose(
                calculated_time,
                recorded_time,
                rel_tol=1e-6,
                abs_tol=0.001
            )
            and math.isclose(
                recalculated_speed,
                recorded_speed,
                rel_tol=1e-6,
                abs_tol=0.01
            )
        )

        status = "PASS" if is_valid else "FAIL"

        if is_valid:
            passed += 1
        else:
            failed += 1

        speed_errors.append(
            speed_difference
        )

        results.append({
            "Camera_ID": row["Camera_ID"],
            "Vehicle_ID": vehicle_id,
            "Vehicle_Class": vehicle_class,
            "Distance_Meters": distance,
            "Line_A_Time": line_a,
            "Line_B_Time": line_b,
            "Recorded_Time_Taken": recorded_time,
            "Calculated_Time_Taken": round(
                calculated_time, 4
            ),
            "Recorded_Speed_KMH": recorded_speed,
            "Recalculated_Speed_KMH": round(
                recalculated_speed, 4
            ),
            "Speed_Difference_KMH": round(
                speed_difference, 4
            ),
            "Status": status
        })

        print(
            f"Vehicle {vehicle_id} ({vehicle_class}) | "
            f"Recorded: {recorded_speed:.2f} km/h | "
            f"Recalculated: {recalculated_speed:.2f} km/h | "
            f"{status}"
        )

    except (ValueError, TypeError) as error:

        failed += 1

        print(
            f"Vehicle {row.get('Vehicle_ID', 'Unknown')}: "
            f"Invalid record - {error}"
        )


total = passed + failed

pass_rate = (
    passed / total * 100
    if total > 0
    else 0
)

mae = (
    mean(speed_errors)
    if speed_errors
    else 0
)


fieldnames = [
    "Camera_ID",
    "Vehicle_ID",
    "Vehicle_Class",
    "Distance_Meters",
    "Line_A_Time",
    "Line_B_Time",
    "Recorded_Time_Taken",
    "Calculated_Time_Taken",
    "Recorded_Speed_KMH",
    "Recalculated_Speed_KMH",
    "Speed_Difference_KMH",
    "Status"
]

with open(
    OUTPUT_CSV,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(results)


print("\n======================================")
print("VIDEO SPEED VALIDATION SUMMARY")
print("======================================")

print(f"Total records: {total}")
print(f"Passed: {passed}")
print(f"Failed: {failed}")

print(f"Pass rate: {pass_rate:.2f}%")

print(
    f"Mean absolute calculation difference: "
    f"{mae:.4f} km/h"
)

print("--------------------------------------")

print(
    "Validation source: Actual vehicle_speed_report.csv"
)

print(
    "Note: This validates calculation consistency, "
    "not real-world speed accuracy."
)

print("--------------------------------------")

print("Report saved at:")
print(OUTPUT_CSV)

print("======================================")
