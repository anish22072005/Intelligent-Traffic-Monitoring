
# SYSTEM ARCHITECTURE AND WORKFLOW

## Project Title
AI-Based Vehicle Detection and Speed Estimation System

## 1. System Overview

The proposed system is an AI-powered traffic monitoring application that detects, classifies and tracks vehicles from recorded traffic footage.

It estimates vehicle speed using virtual line crossing and calibrated road distance. Vehicles exceeding the configured speed limit generate violation events with evidence snapshots.

The events are stored in MongoDB and made accessible through FastAPI and a Streamlit dashboard.

## 2. System Architecture

```text
                 INPUT VIDEO
                traffic.mp4
                     |
                     v
              OPENCV VIDEO READER
                     |
                     v
              YOLO11 DETECTION
                     |
                     v
             VEHICLE CLASSIFICATION
             Car | Truck | Bus | Motorcycle
                     |
                     v
               BYTETRACK
              Vehicle Tracking IDs
                     |
                     v
             ROI AND VIRTUAL LINES
                     |
                     v
             SPEED ESTIMATION
           Distance / Time x 3.6
                     |
                     v
             OVERSPEED DETECTION
                     |
               +-----+-----+
               |           |
             Normal      Violation
               |           |
               v           v
             Continue   SNAPSHOT CAPTURE
                           |
                           v
                     MONGODB STORAGE
                           |
                           v
                       FASTAPI
                           |
                           v
                  STREAMLIT DASHBOARD
                           |
             +-------------+-------------+
             |             |             |
          Overview     Violations    Evidence
```

## 3. Technology Stack

| Component | Technology | Purpose |
|---|---|---|
| Programming | Python | Main application |
| Object Detection | YOLO11 | Vehicle detection |
| Image Processing | OpenCV | Video processing |
| Object Tracking | ByteTrack | Vehicle tracking |
| Calibration | OpenCV | ROI and virtual lines |
| Speed Estimation | Python | Speed calculation |
| Database | MongoDB | Violation storage |
| Backend API | FastAPI | REST API |
| Dashboard | Streamlit | Monitoring interface |
| Data Analysis | Pandas, NumPy | Data processing |

## 4. Module Description

### 4.1 Vehicle Detection

YOLO11 detects vehicles in each video frame and identifies their classes.

Target classes:
- Car
- Motorcycle
- Bus
- Truck

### 4.2 Vehicle Tracking

ByteTrack assigns tracking IDs to detected vehicles and maintains their identity across video frames.

### 4.3 ROI and Calibration

A Region of Interest restricts analysis to the selected road area.

Two virtual lines are configured with a known physical separation.

### 4.4 Speed Estimation

The system calculates the time taken by a tracked vehicle to cross the two virtual lines.

Formula:

Speed (km/h) = Distance (m) / Time (s) x 3.6

### 4.5 Overspeed Detection

The estimated speed is compared against a configurable speed limit.

If the estimated speed exceeds the configured threshold, the system creates a violation event.

### 4.6 Evidence Capture

The system captures an annotated vehicle image and saves it inside:

output/evidence/

### 4.7 Database

MongoDB stores violation information, including:
- Camera ID
- Tracking ID
- Vehicle class
- Estimated speed
- Speed limit
- Direction
- Timestamp
- Snapshot path

### 4.8 Backend API

FastAPI exposes endpoints to retrieve system health, statistics and violation records.

### 4.9 Dashboard

Streamlit provides an interface for monitoring:
- Total violations
- Average and maximum recorded speed
- Vehicle category breakdown
- Violation records
- Evidence snapshots

## 5. Project Workflow

1. Load the traffic video.
2. Read frames using OpenCV.
3. Detect vehicles using YOLO11.
4. Track vehicles using ByteTrack.
5. Identify vehicles crossing virtual lines.
6. Calculate elapsed time.
7. Estimate vehicle speed.
8. Compare speed against the configured limit.
9. Capture evidence for overspeed events.
10. Store event records in MongoDB.
11. Expose records using FastAPI.
12. Display results using Streamlit.

## 6. Output Files

| File | Description |
|---|---|
| speed_estimation.mp4 | Speed estimation output |
| tracked_video.mp4 | Vehicle tracking output |
| detected_video.mp4 | Vehicle detection output |
| vehicle_speed_report.csv | Speed records |
| violation_report.csv | Violation records |
| performance_benchmark.csv | Performance metrics |
| detection_accuracy_report.csv | Detection evaluation |
| speed_validation_report.csv | Formula validation |
| video_speed_validation_report.csv | Video-derived speed consistency check |
| output/evidence/ | Violation snapshots |

## 7. Conclusion

The architecture integrates computer vision, object tracking, speed estimation, event management, database storage and web-based monitoring into a single traffic monitoring prototype.

The modular architecture allows individual components to be tested and improved independently.
```

### 2. Save and verify

Your project should now contain:

- `README.md`
- `requirements.txt`
- `TEST_CASES.md`
- `SYSTEM_ARCHITECTURE.md`

<badge color="success">Architecture documentation prepared</badge>

### 3. Next: Final internship presentation

We'll now prepare a professional PowerPoint covering the problem statement, objectives, architecture, implementation, technologies, actual results, limitations and future scope.

We'll use your actual benchmark and API results, not invented numbers.