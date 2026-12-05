from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET = "is_canceled"
DATA_PATH = ROOT / "data" / "raw" / "dataset_practica_final.csv"
MODELS_PATH = ROOT / "models"
OUTPUTS_PATH = ROOT / "outputs"


COLUMNS_TO_DROP = [
    "reservation_status",
    "reservation_status_date",
]

CATEGORICAL_FEATURES = [
    "hotel",
    "arrival_date_month",
    "meal",
    "country",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "assigned_room_type",
    "deposit_type",
    "agent",
    "company",
    "customer_type",
]

NUMERIC_FEATURES = [
    "lead_time",
    "arrival_date_year",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "booking_changes",
    "days_in_waiting_list",
    "required_car_parking_spaces",
    "total_of_special_requests",
    "adr",
]

BOOL_FEATURES = [
    "is_repeated_guest",
]