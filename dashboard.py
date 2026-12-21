
import os
from pathlib import Path

import requests
import pandas as pd
import streamlit as st






BASE_DIR = Path(__file__).resolve().parent

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Intelligent Traffic Monitoring",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)






def api_get(endpoint):

    try:

        response = requests.get(
            f"{API_URL}{endpoint}",
            timeout=10
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:

        st.error(f"API request failed: {error}")
        return None


def get_all_violations():

    data = api_get("/violations?limit=10000")

    if data is None:
        return []

    return data.get("violations", [])


def get_statistics():

    return api_get("/stats")






st.markdown("""
<style>

.stApp {
    background-color: #101722;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1, h2, h3 {
    color: #f1f5f9;
}

div[data-testid="stMetric"] {
    background-color: #1e293b;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #334155;
}

div[data-testid="stMetricValue"] {
    color: #f8fafc;
}

div[data-testid="stMetricLabel"] {
    color: #cbd5e1;
}

</style>
""", unsafe_allow_html=True)






st.sidebar.title("🚦 TRAFFIC MONITOR")

st.sidebar.caption(
    "Intelligent Traffic Monitoring System"
)

st.sidebar.divider()

st.sidebar.markdown("### Navigation")

page = st.sidebar.radio(
    "Select Section",
    [
        "Overview",
        "Violation Records",
        "Vehicle Analytics",
        "Evidence Gallery"
    ]
)

st.sidebar.divider()

if st.sidebar.button(
    "🔄 Refresh Dashboard",
    use_container_width=True
):

    st.rerun()

st.sidebar.caption(
    "YOLO11 | ByteTrack | MongoDB | FastAPI"
)






health = api_get("/health")

if health is None:

    st.error(
        "Cannot connect to FastAPI. "
        "Please start the backend."
    )

    st.code("uvicorn api.main:app --reload")

    st.stop()


if health.get("database") != "connected":

    st.error("MongoDB connection is unavailable.")
    st.stop()






statistics = get_statistics()
violations = get_all_violations()

if statistics is None:

    st.error("Unable to retrieve violation statistics.")
    st.stop()

df = pd.DataFrame(violations)






st.title("🚦 Intelligent Traffic Monitoring System")

st.markdown(
    "### AI-Based Traffic Analysis"
)

st.caption(
    "Vehicle detection, tracking, speed monitoring "
    "and overspeeding event management."
)

st.divider()






if page == "Overview":

    st.subheader("Traffic Monitoring Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Violations",
        statistics.get("total_violations", 0)
    )

    col2.metric(
        "Average Speed",
        f"{statistics.get('average_speed', 0):.2f} km/h"
    )

    col3.metric(
        "Maximum Speed",
        f"{statistics.get('maximum_speed', 0):.2f} km/h"
    )

    st.divider()

    st.subheader("Recent Violation Events")

    if df.empty:

        st.info("No violation records are currently available.")

    else:

        display_columns = [
            column for column in [
                "camera_id",
                "tracking_id",
                "vehicle_class",
                "estimated_speed",
                "speed_limit",
                "direction",
                "timestamp"
            ]
            if column in df.columns
        ]

        st.dataframe(
            df[display_columns].head(10),
            use_container_width=True,
            hide_index=True
        )






elif page == "Violation Records":

    st.subheader("All Stored Violation Records")

    if df.empty:

        st.info("No violation events found in MongoDB.")

    else:

        st.write(
            f"Total records retrieved: {len(df)}"
        )


        if "vehicle_class" in df.columns:

            vehicle_types = (
                ["All"] +
                sorted(
                    df["vehicle_class"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )
            )

            selected_vehicle = st.selectbox(
                "Filter by vehicle type",
                vehicle_types
            )

            if selected_vehicle != "All":

                df = df[
                    df["vehicle_class"].astype(str)
                    == selected_vehicle
                ]


        if "estimated_speed" in df.columns:

            speed_values = pd.to_numeric(
                df["estimated_speed"],
                errors="coerce"
            ).dropna()

            if not speed_values.empty:

                minimum_speed = float(speed_values.min())
                maximum_speed = float(speed_values.max())

                if minimum_speed < maximum_speed:

                    selected_speed = st.slider(
                        "Minimum estimated speed (km/h)",
                        min_value=minimum_speed,
                        max_value=maximum_speed,
                        value=minimum_speed
                    )

                    df = df[
                        pd.to_numeric(
                            df["estimated_speed"],
                            errors="coerce"
                        ) >= selected_speed
                    ]

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        csv_data = df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Violation Records CSV",
            data=csv_data,
            file_name="violation_records.csv",
            mime="text/csv"
        )






elif page == "Vehicle Analytics":

    st.subheader("Vehicle Analytics")

    breakdown = statistics.get(
        "vehicle_breakdown",
        {}
    )

    if breakdown:

        chart_data = pd.DataFrame(
            list(breakdown.items()),
            columns=["Vehicle Type", "Violations"]
        )

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("#### Vehicle-wise Violations")

            st.bar_chart(
                chart_data.set_index("Vehicle Type")
            )

        with col2:

            st.markdown("#### Vehicle Distribution")

            st.dataframe(
                chart_data,
                use_container_width=True,
                hide_index=True
            )

    else:

        st.info(
            "Vehicle analytics will appear after events are stored."
        )

    if not df.empty and "estimated_speed" in df.columns:

        st.divider()

        st.subheader("Speed Analysis")

        speed_data = pd.to_numeric(
            df["estimated_speed"],
            errors="coerce"
        ).dropna()

        st.line_chart(
            speed_data.reset_index(drop=True)
        )






elif page == "Evidence Gallery":

    st.subheader("Violation Evidence Gallery")

    if df.empty:

        st.info("No violation evidence is available.")

    elif "snapshot_path" not in df.columns:

        st.warning(
            "Snapshot paths are not available in the records."
        )

    else:

        evidence_records = df[
            df["snapshot_path"].notna()
        ]

        if evidence_records.empty:

            st.info("No snapshot paths have been recorded.")

        else:

            for _, record in evidence_records.iterrows():

                snapshot_path = str(
                    record["snapshot_path"]
                )

                candidate = (
                    BASE_DIR / snapshot_path
                ).resolve()


                try:

                    candidate.relative_to(
                        BASE_DIR.resolve()
                    )

                except ValueError:

                    st.warning(
                        "Invalid evidence path skipped."
                    )

                    continue

                with st.expander(
                    f"Vehicle ID: {record.get('tracking_id', 'Unknown')}"
                ):

                    col1, col2 = st.columns(2)

                    with col1:

                        st.write(
                            "**Vehicle:**",
                            record.get("vehicle_class", "Unknown")
                        )

                        st.write(
                            "**Estimated speed:**",
                            record.get("estimated_speed", "N/A"),
                            "km/h"
                        )

                        st.write(
                            "**Speed limit:**",
                            record.get("speed_limit", "N/A"),
                            "km/h"
                        )

                        st.write(
                            "**Camera:**",
                            record.get("camera_id", "N/A")
                        )

                        st.write(
                            "**Direction:**",
                            record.get("direction", "N/A")
                        )

                        st.write(
                            "**Timestamp:**",
                            str(record.get("timestamp", "N/A"))
                        )

                    with col2:

                        if candidate.is_file():

                            st.image(
                                str(candidate),
                                caption="Violation Evidence",
                                use_container_width=True
                            )

                        else:

                            st.warning(
                                f"Snapshot not found: {snapshot_path}"
                            )






st.divider()

st.caption(
    "INTELLIGENT TRAFFIC MONITORING SYSTEM"
)

st.caption(
    "YOLO11 • ByteTrack • OpenCV • MongoDB • FastAPI • Streamlit"
)
