"""
Flask API Server for Surveillance Analytics System
Main entry point for the application
"""

import os
import uuid
import json
from datetime import datetime
from pathlib import Path
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from werkzeug.utils import secure_filename

from config import (
    UPLOAD_DIR, EVIDENCE_DIR, API_HOST, API_PORT, 
    DEBUG_MODE, THRESHOLDS
)
from models.clip_model import CLIPAnomalyDetector
from models.pose_estimator import PoseEstimator
from models.face_detector import FaceDetector
from models.temporal_model import TemporalAnalyzer
from detectors.anomaly_detector import AnomalyDetector
from utils.video_processor import VideoProcessor
from utils.evidence_extractor import EvidenceExtractor
from utils.explainer import AnomalyExplainer
from database.db_manager import DatabaseManager

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Initialize components
db = DatabaseManager()
clip_detector = CLIPAnomalyDetector()
pose_estimator = PoseEstimator()
face_detector = FaceDetector()
temporal_analyzer = TemporalAnalyzer()
anomaly_detector = AnomalyDetector(
    clip_detector, pose_estimator, temporal_analyzer
)
video_processor = VideoProcessor()
evidence_extractor = EvidenceExtractor()
explainer = AnomalyExplainer()

# Allowed video extensions
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'webm'}


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "version": "1.0.0"
    })


@app.route('/api/upload', methods=['POST'])
def upload_video():
    """Upload a video file for analysis"""
    if 'video' not in request.files:
        return jsonify({"error": "No video file provided"}), 400
    
    file = request.files['video']
    
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400
    
    if not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type"}), 400
    
    # Generate unique video ID
    video_id = str(uuid.uuid4())
    filename = secure_filename(file.filename)
    extension = filename.rsplit('.', 1)[1].lower()
    save_path = UPLOAD_DIR / f"{video_id}.{extension}"
    
    # Save file
    file.save(str(save_path))
    
    # Get video metadata
    metadata = video_processor.get_metadata(str(save_path))
    
    # Store in database
    db.create_video_record(video_id, filename, metadata)
    
    return jsonify({
        "video_id": video_id,
        "filename": filename,
        "metadata": metadata,
        "message": "Video uploaded successfully"
    })


@app.route('/api/analyze/<video_id>', methods=['POST'])
def analyze_video(video_id):
    """Start analysis of an uploaded video"""
    # Get video record
    video = db.get_video(video_id)
    if not video:
        return jsonify({"error": "Video not found"}), 404
    
    # Find video file
    video_path = None
    for ext in ALLOWED_EXTENSIONS:
        path = UPLOAD_DIR / f"{video_id}.{ext}"
        if path.exists():
            video_path = path
            break
    
    if not video_path:
        return jsonify({"error": "Video file not found"}), 404
    
    # Update status
    db.update_video_status(video_id, "processing")
    
    try:
        # Process video and detect anomalies
        results = process_video_for_anomalies(str(video_path), video_id)
        
        # Update status
        db.update_video_status(video_id, "completed")
        
        return jsonify({
            "video_id": video_id,
            "status": "completed",
            "anomalies_detected": len(results),
            "results": results
        })
        
    except Exception as e:
        db.update_video_status(video_id, "failed")
        return jsonify({"error": str(e)}), 500


def process_video_for_anomalies(video_path, video_id):
    """Main processing pipeline for anomaly detection"""
    results = []
    
    # Extract frames
    frames, timestamps = video_processor.extract_frames(video_path)
    
    # Process in batches
    for i in range(0, len(frames), 16):
        batch_frames = frames[i:i+16]
        batch_timestamps = timestamps[i:i+16]
        
        # Run CLIP-based detection
        clip_scores = clip_detector.detect_batch(batch_frames)
        
        # Run pose estimation
        poses = pose_estimator.estimate_batch(batch_frames)
        
        # Temporal analysis
        temporal_features = temporal_analyzer.analyze(poses)
        
        # Combined anomaly detection
        anomalies = anomaly_detector.detect(
            batch_frames, clip_scores, poses, temporal_features
        )
        
        # Process detected anomalies
        for anomaly in anomalies:
            frame_idx = i + anomaly['frame_index']
            timestamp = batch_timestamps[anomaly['frame_index']]
            
            # Face detection
            faces = face_detector.detect(batch_frames[anomaly['frame_index']])
            
            # Extract evidence clip
            evidence_path = evidence_extractor.extract(
                video_path, video_id, timestamp, anomaly['type']
            )
            
            # Generate explanation
            explanation = explainer.explain(
                batch_frames[anomaly['frame_index']],
                anomaly['type'],
                anomaly['confidence'],
                poses[anomaly['frame_index']] if anomaly['frame_index'] < len(poses) else None
            )
            
            # Create event record
            event_id = str(uuid.uuid4())
            event = {
                "event_id": event_id,
                "video_id": video_id,
                "type": anomaly['type'],
                "timestamp": timestamp,
                "confidence": anomaly['confidence'],
                "explanation": explanation,
                "evidence_path": str(evidence_path),
                "faces_detected": len(faces),
                "face_images": [f.tolist() for f in faces[:3]],  # Max 3 faces
                "created_at": datetime.now().isoformat()
            }
            
            # Store in database
            db.create_event(event)
            results.append(event)
    
    return results


@app.route('/api/events', methods=['GET'])
def get_events():
    """Get all detected events with pagination"""
    page = request.args.get('page', 1, type=int)
    per_page = request.args.get('per_page', 20, type=int)
    event_type = request.args.get('type', None)
    
    events = db.get_events(page, per_page, event_type)
    total = db.get_events_count(event_type)
    
    return jsonify({
        "events": events,
        "pagination": {
            "page": page,
            "per_page": per_page,
            "total": total,
            "pages": (total + per_page - 1) // per_page
        }
    })


@app.route('/api/events/<event_id>', methods=['GET'])
def get_event(event_id):
    """Get details of a specific event"""
    event = db.get_event(event_id)
    if not event:
        return jsonify({"error": "Event not found"}), 404
    
    return jsonify(event)


@app.route('/api/evidence/<event_id>', methods=['GET'])
def get_evidence(event_id):
    """Download evidence clip for an event"""
    event = db.get_event(event_id)
    if not event:
        return jsonify({"error": "Event not found"}), 404
    
    evidence_path = Path(event['evidence_path'])
    if not evidence_path.exists():
        return jsonify({"error": "Evidence file not found"}), 404
    
    return send_file(
        str(evidence_path),
        mimetype='video/mp4',
        as_attachment=True,
        download_name=f"evidence_{event_id}.mp4"
    )


@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Get system statistics"""
    stats = db.get_statistics()
    return jsonify(stats)


@app.route('/api/thresholds', methods=['GET'])
def get_thresholds():
    """Get current detection thresholds"""
    return jsonify(THRESHOLDS)


@app.route('/api/thresholds', methods=['PUT'])
def update_thresholds():
    """Update detection thresholds"""
    data = request.json
    for key, value in data.items():
        if key in THRESHOLDS:
            THRESHOLDS[key] = float(value)
    return jsonify(THRESHOLDS)


if __name__ == '__main__':
    print("=" * 50)
    print("Surveillance Analytics System")
    print("=" * 50)
    print(f"Starting server on {API_HOST}:{API_PORT}")
    print(f"Debug mode: {DEBUG_MODE}")
    print("=" * 50)
    
    app.run(
        host=API_HOST,
        port=API_PORT,
        debug=DEBUG_MODE
    )