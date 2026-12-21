
# TEST CASES AND VALIDATION REPORT

## Project
AI-Based Vehicle Detection and Speed Estimation System

## Technology Stack
- Python
- YOLO11
- OpenCV
- ByteTrack
- MongoDB
- FastAPI
- Streamlit

---

## 1. Vehicle Detection

| Test ID | Test Description | Expected Result | Status |
|---|---|---|---|
| TC01 | Detect vehicles in traffic video | Vehicles identified using YOLO11 | Completed |
| TC02 | Classify cars, motorcycles, buses and trucks | Vehicle classes identified | Completed |
| TC03 | Evaluate detection using manually annotated frames | Precision, recall and F1 calculated | Preliminary |

### Preliminary Detection Evaluation

- Frames evaluated: 1
- Ground-truth vehicles: 13
- YOLO predictions: 14
- True Positives: 9
- False Positives: 5
- False Negatives: 4
- Precision: 64.29%
- Recall: 69.23%
- F1 Score: 66.67%

Note: This is a preliminary single-frame evaluation, not a representative accuracy measurement.

---

## 2. Vehicle Tracking

| Test ID | Test Description | Expected Result | Status |
|---|---|---|---|
| TC04 | Integrate ByteTrack | Vehicles receive tracking IDs | Completed |
| TC05 | Maintain tracking IDs across frames | Consistent vehicle tracking | Completed |
| TC06 | Track multiple vehicles | Multiple vehicles tracked simultaneously | Completed |

---

## 3. Speed Estimation

| Test ID | Test Description | Expected Result | Status |
|---|---|---|---|
| TC07 | Detect virtual line crossings | Crossing timestamps recorded | Completed |
| TC08 | Calculate elapsed time | Time difference calculated | Completed |
| TC09 | Calculate vehicle speed | Speed displayed in km/h | Completed |
| TC10 | Validate speed formula | Correct mathematical results | Passed |
| TC11 | Compare against independent reference speed | Real-world speed error measured | Not verified |

### Speed Formula Validation

- Total test cases: 5
- Passed: 5
- Failed: 0
- Pass rate: 100%

Note: Formula validation does not establish real-world speed accuracy.

---

## 4. Overspeed Detection

| Test ID | Test Description | Expected Result | Status |
|---|---|---|---|
| TC12 | Configure speed threshold | Speed limit applied | Completed |
| TC13 | Detect overspeeding vehicles | Violation generated when speed exceeds limit | Completed |
| TC14 | Prevent repeated alerts for same track ID in one run | One event per tracked vehicle | Implemented |
| TC15 | Verify duplicate prevention across separate runs | Duplicate events prevented persistently | Not verified |

---

## 5. Evidence Capture and Database

| Test ID | Test Description | Expected Result | Status |
|---|---|---|---|
| TC16 | Capture violation snapshot | Image saved in evidence folder | Completed |
| TC17 | Store violation in MongoDB | Event record inserted | Completed |
| TC18 | Retrieve stored violations | Records returned through API | Passed |
| TC19 | Check evidence directory | Snapshot files found | Passed |

### Evidence Validation

- Evidence directory: output/evidence/
- Snapshot images found: 15

### Sample MongoDB Statistics

- Total violation records: 28
- Average recorded speed: 57.56 km/h
- Maximum recorded speed: 72.5 km/h
- Cars: 17
- Trucks: 7
- Motorcycles: 4

---

## 6. FastAPI and Dashboard

| Test ID | Test Description | Expected Result | Status |
|---|---|---|---|
| TC20 | Check API health | HTTP 200 response | Passed |
| TC21 | Retrieve statistics | Statistics returned successfully | Passed |
| TC22 | Retrieve violation records | JSON records returned | Passed |
| TC23 | Display monitoring dashboard | Dashboard accessible | Completed |
| TC24 | Display evidence gallery | Snapshot gallery accessible | Completed |

---

## 7. Performance Benchmarking

### Benchmark Results

- Video frames processed: 623
- Total processing time: 30.72 seconds
- Average frame processing time: 28.78 ms
- 95th percentile frame time: 29.45 ms
- Maximum frame time: 1521.83 ms
- Average processing FPS: 20.28
- Average inference FPS: 34.74
- Total vehicle detections: 7999
- Unique tracking IDs: 124

---

## 8. Limitations

1. Real-world speed accuracy remains unverified because independent reference speed measurements were unavailable.
2. Detection evaluation is preliminary and requires a larger labelled test set.
3. Duplicate prevention across separate processing runs requires further validation.
4. The speed estimation depends on correct camera calibration and measured road distance.
5. The application is a prototype and not a certified traffic enforcement system.

---

## 9. Conclusion

The project integrates YOLO11-based vehicle detection, ByteTrack tracking, virtual-line-based speed estimation, overspeed detection, evidence capture, MongoDB storage, FastAPI endpoints and a Streamlit monitoring dashboard.

The system successfully demonstrates an end-to-end traffic monitoring workflow on recorded traffic footage. Performance benchmarking, API verification, mathematical speed validation and preliminary detection evaluation were conducted.

Further calibration and testing with independent reference measurements are required before claiming real-world speed accuracy.
