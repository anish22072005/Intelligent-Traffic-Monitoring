
from database.mongodb import (
    insert_violation,
    get_all_violations,
    get_violation_count
)

print("\n========== MONGODB TEST ==========")


sample_event = {
    "camera_id": "CAM_01",
    "tracking_id": 101,
    "vehicle_class": "car",
    "estimated_speed": 68.5,
    "speed_limit": 50,
    "direction": "forward",
    "snapshot_path": "output/evidence/test_vehicle.jpg",
    "violation_type": "overspeeding"
}

inserted_id = insert_violation(sample_event)

if inserted_id:

    print("\nSample event inserted!")

    print("\nRetrieving stored events:")

    records = get_all_violations()

    for record in records:
        print(record)

    print("\nTotal violations:", get_violation_count())

else:

    print("Test insertion failed.")

print("\n========== TEST COMPLETED ==========")
