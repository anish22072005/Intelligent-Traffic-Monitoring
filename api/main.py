
from datetime import datetime, timezone
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from database.mongodb import (
    insert_violation,
    get_all_violations,
    get_violation_by_id,
    get_violation_count,
    violations_collection
)






app = FastAPI(
    title="Intelligent Traffic Monitoring API",
    description=(
        "REST API for storing and retrieving "
        "vehicle overspeeding events."
    ),
    version="1.0.0"
)






class ViolationEvent(BaseModel):

    camera_id: str = "CAM_01"

    tracking_id: int

    vehicle_class: str

    estimated_speed: float = Field(gt=0)

    speed_limit: float = Field(gt=0)

    direction: str

    snapshot_path: Optional[str] = None

    violation_type: str = "overspeeding"

    timestamp: Optional[datetime] = None






@app.get("/")
def home():

    return {
        "project": "Gotisheel Traffic Monitoring System",
        "message": "FastAPI backend is running",
        "version": "1.0.0",
        "documentation": "/docs"
    }






@app.get("/health")
def health_check():

    try:

        if violations_collection is None:
            raise ConnectionError("MongoDB is unavailable.")

        violations_collection.database.client.admin.command("ping")

        return {
            "status": "healthy",
            "api": "running",
            "database": "connected"
        }

    except Exception as error:

        raise HTTPException(
            status_code=503,
            detail=f"Database connection failed: {str(error)}"
        )






@app.post("/violations", status_code=201)
def create_violation(event: ViolationEvent):

    if event.estimated_speed <= event.speed_limit:

        raise HTTPException(
            status_code=400,
            detail="Vehicle speed does not exceed the speed limit."
        )

    try:

        event_data = event.model_dump(exclude_none=True)

        if "timestamp" not in event_data:
            event_data["timestamp"] = datetime.now(timezone.utc)

        inserted_id = insert_violation(event_data)

        if not inserted_id:

            raise HTTPException(
                status_code=500,
                detail="Could not save violation."
            )

        return {
            "message": "Violation stored successfully",
            "violation_id": inserted_id,
            "data": event_data
        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )






@app.get("/violations")
def get_violations(
    limit: int = Query(default=100, ge=1, le=10000)
):

    try:

        records = get_all_violations(limit)

        return {
            "total_records": len(records),
            "violations": records
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )






@app.get("/violations/{violation_id}")
def get_single_violation(violation_id: str):

    try:

        record = get_violation_by_id(violation_id)

        if record is None:

            raise HTTPException(
                status_code=404,
                detail="Violation not found."
            )

        return record

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )






@app.get("/stats")
def get_statistics():

    try:

        records = get_all_violations(limit=10000)

        total = get_violation_count()

        if not records:

            return {
                "total_violations": total,
                "average_speed": 0,
                "maximum_speed": 0,
                "vehicle_breakdown": {}
            }

        speeds = [
            float(record["estimated_speed"])
            for record in records
            if record.get("estimated_speed") is not None
        ]

        vehicle_breakdown = {}

        for record in records:

            vehicle = record.get(
                "vehicle_class",
                "unknown"
            )

            vehicle_breakdown[vehicle] = (
                vehicle_breakdown.get(vehicle, 0) + 1
            )

        return {
            "total_violations": total,

            "average_speed": (
                round(sum(speeds) / len(speeds), 2)
                if speeds else 0
            ),

            "maximum_speed": (
                max(speeds) if speeds else 0
            ),

            "vehicle_breakdown": vehicle_breakdown
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
