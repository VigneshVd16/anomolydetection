"""
Configuration Settings for Surveillance Analytics System
"""

import os
from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"
EVIDENCE_DIR = BASE_DIR / "evidence"
DATABASE_DIR = BASE_DIR / "database"

# Create directories if they don't exist
for dir_path in [UPLOAD_DIR, EVIDENCE_DIR, DATABASE_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Model settings
CLIP_MODEL = "ViT-B/32"
DEVICE = "cuda" if os.environ.get("USE_GPU", "false").lower() == "true" else "cpu"

# Video processing
FRAME_RATE = 5  # Frames per second to analyze
BATCH_SIZE = 16
TEMPORAL_WINDOW = 30  # Number of frames for temporal analysis

# Anomaly detection thresholds
THRESHOLDS = {
    "fighting": 0.75,
    "smoking": 0.70,
    "phone_usage": 0.65,
    "loitering": 0.60,
    "unsafe_posture": 0.70
}

# Loitering specific settings
LOITERING_TIME_THRESHOLD = 300  # 5 minutes in seconds
LOITERING_AREA_THRESHOLD = 50   # Pixels movement threshold

# Face detection settings
FACE_DETECTION_CONFIDENCE = 0.7
FACE_MIN_SIZE = (30, 30)

# Evidence extraction
EVIDENCE_PADDING = 5  # Seconds before and after anomaly
EVIDENCE_FORMAT = "mp4"

# Privacy settings
BLUR_FACES_IN_LOGS = True
MAX_RETENTION_DAYS = 30

# API settings
API_HOST = "0.0.0.0"
API_PORT = 5000
DEBUG_MODE = False

# Database
DATABASE_URL = f"sqlite:///{DATABASE_DIR}/events.db"

# Notification settings
ENABLE_EMAIL_NOTIFICATIONS = False
ADMIN_EMAILS = []

# CLIP text prompts for anomaly detection
ANOMALY_PROMPTS = {
    "fighting": [
        "two people fighting",
        "people punching each other",
        "physical violence between people",
        "aggressive physical confrontation",
        "people in a fist fight"
    ],
    "smoking": [
        "person smoking a cigarette",
        "person holding a cigarette",
        "person vaping",
        "smoke coming from person's mouth",
        "person with cigarette in hand"
    ],
    "phone_usage": [
        "person looking at phone",
        "person texting on mobile phone",
        "person holding smartphone",
        "person using cell phone",
        "person distracted by phone"
    ],
    "loitering": [
        "person standing idle",
        "person waiting around",
        "suspicious person lingering",
        "person not moving",
        "stationary person in area"
    ],
    "unsafe_posture": [
        "person falling down",
        "person collapsed on ground",
        "person in dangerous position",
        "person slumped over",
        "person with bad ergonomic posture"
    ],
    "normal": [
        "person walking normally",
        "people working",
        "normal office activity",
        "regular daily activities",
        "safe workplace behavior"
    ]
}