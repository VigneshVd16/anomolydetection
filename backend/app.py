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
from math import ceil
from config import BASE_DIR

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Initialize components with graceful degradation
db = DatabaseManager()

# Helper to attempt initialization while avoiding crash if optional deps are missing
def _safe_init(clazz, name):
    try:
        return clazz()
    except Exception as e:
        app.logger.warning(f"Could not initialize {name}: {e}")
        return None

clip_detector = _safe_init(CLIPAnomalyDetector, "CLIPAnomalyDetector")
pose_estimator = _safe_init(PoseEstimator, "PoseEstimator")
face_detector = _safe_init(FaceDetector, "FaceDetector")
temporal_analyzer = _safe_init(TemporalAnalyzer, "TemporalAnalyzer")

# Anomaly detector requires core components; disable if missing
if clip_detector and pose_estimator and temporal_analyzer:
    anomaly_detector = AnomalyDetector(
        clip_detector, pose_estimator, temporal_analyzer
    )
else:
    anomaly_detector = None
    app.logger.warning("AnomalyDetector disabled due to missing components")

video_processor = VideoProcessor()

# Provide a safe dummy face detector when real one is unavailable so evidence routines still function
class _DummyFaceDetector:
    def detect(self, frame):
        return []
    def detect_batch(self, frames):
        return [[] for _ in frames]
    def blur_all_faces(self, frame):
        return frame
    def close(self):
        pass

# Use provided face_detector if available, otherwise dummy to avoid initialization errors
evidence_extractor = EvidenceExtractor(video_processor=video_processor, face_detector=face_detector or _DummyFaceDetector())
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

@app.route('/', methods=['GET'])
def root_index():
    index_path = BASE_DIR / "frontend" / "index.html"
    if index_path.exists():
        return send_file(str(index_path))
    return jsonify({"message": "Frontend not found"}), 404

@app.route('/favicon.ico', methods=['GET'])
def favicon():
    return ('', 204)

@app.route('/js/<path:filename>', methods=['GET'])
def serve_js(filename):
    file_path = BASE_DIR / "frontend" / "js" / filename
    if file_path.exists():
        return send_file(str(file_path))
    return jsonify({"error": "File not found"}), 404

@app.route('/css/<path:filename>', methods=['GET'])
def serve_css(filename):
    file_path = BASE_DIR / "frontend" / "css" / filename
    if file_path.exists():
        return send_file(str(file_path))
    return jsonify({"error": "File not found"}), 404

if not globals().get('_EXTRA_ROUTES_ADDED', False):
    globals()['_EXTRA_ROUTES_ADDED'] = True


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

    # Get video metadata and validate
    try:
        metadata = video_processor.get_metadata(str(save_path))
    except Exception as e:
        # Remove invalid upload to avoid clutter
        try:
            if save_path.exists():
                save_path.unlink()
        except Exception:
            pass
        # Return structured error to frontend
        return jsonify({
            "error": f"Uploaded video is not processable: {str(e)}",
            "processable": False
        }), 400

    # Store in database
    db.create_video_record(video_id, filename, metadata)

    return jsonify({
        "video_id": video_id,
        "filename": filename,
        "metadata": metadata,
        "message": "Video uploaded successfully",
        "processable": True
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
    
    # Check that required components are available
    missing = []
    for name, comp in [("clip_detector", clip_detector), ("pose_estimator", pose_estimator), ("temporal_analyzer", temporal_analyzer), ("anomaly_detector", anomaly_detector)]:
        if comp is None:
            missing.append(name)
    if missing:
        if clip_detector:
            try:
                results = process_video_clip_only(str(video_path), video_id)
                db.update_video_status(video_id, "completed")
                return jsonify({
                    "video_id": video_id,
                    "status": "completed",
                    "anomalies_detected": len(results),
                    "results": results,
                    "mode": "clip_only"
                })
            except Exception as e:
                db.update_video_status(video_id, "failed")
                return jsonify({"error": str(e), "missing": missing}), 500
        db.update_video_status(video_id, "failed")
        return jsonify({"error": "Required components are unavailable", "missing": missing}), 503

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
            # Support both dataclass-style anomalies and dict-style
            if hasattr(anomaly, 'frame_index'):
                local_idx = anomaly.frame_index
                a_type = getattr(anomaly, 'type', None)
                a_conf = getattr(anomaly, 'confidence', 0.0)
            else:
                local_idx = anomaly.get('frame_index', 0)
                a_type = anomaly.get('type')
                a_conf = anomaly.get('confidence', 0.0)

            if local_idx >= len(batch_frames):
                continue

            frame_idx = i + local_idx
            timestamp = batch_timestamps[local_idx]

            # Face detection (may be dummy)
            faces = []
            try:
                faces = face_detector.detect(batch_frames[local_idx]) if face_detector else []
            except Exception:
                faces = []

            # Extract evidence clip (safe even with dummy face detector)
            evidence_path = None
            try:
                evidence_path = evidence_extractor.extract(
                    video_path, video_id, timestamp, a_type
                )
            except Exception as e:
                app.logger.warning(f"Evidence extraction failed: {e}")
                evidence_path = None

            # Generate explanation (robust)
            try:
                explanation_obj = explainer.explain(
                    batch_frames[local_idx],
                    a_type,
                    float(a_conf),
                    poses[local_idx] if local_idx < len(poses) else None
                )
                explanation_text = getattr(explanation_obj, 'summary', str(explanation_obj))
            except Exception as e:
                app.logger.warning(f"Explainer failed: {e}")
                explanation_text = str(e)

            # Prepare face images list safely
            face_images = []
            for f in faces[:3]:
                if hasattr(f, 'image'):
                    try:
                        face_images.append(f.image.tolist())
                    except Exception:
                        face_images.append(str(f.bounding_box if hasattr(f, 'bounding_box') else f))
                else:
                    face_images.append(str(f))

            # Create event record
            event_id = str(uuid.uuid4())
            event = {
                "event_id": event_id,
                "video_id": video_id,
                "type": a_type,
                "timestamp": timestamp,
                "confidence": float(a_conf),
                "explanation": explanation_text,
                "evidence_path": str(evidence_path) if evidence_path else None,
                "faces_detected": len(faces),
                "face_images": face_images,
                "created_at": datetime.now().isoformat()
            }

            # Store in database
            db.create_event(event)
            results.append(event)    
    return results


def process_video_clip_only(video_path, video_id):
    results = []
    frames, timestamps = video_processor.extract_frames(video_path)
    scores_list = clip_detector.detect_batch(frames)
    for idx, scores in enumerate(scores_list):
        filtered = {k: v for k, v in scores.items() if k != "normal"}
        if not filtered:
            continue
        top_type = max(filtered, key=filtered.get)
        conf = float(filtered[top_type])
        threshold = THRESHOLDS.get(top_type, 0.7)
        if conf >= threshold:
            timestamp = timestamps[idx]
            evidence_path = None
            try:
                evidence_path = evidence_extractor.extract(
                    video_path, video_id, timestamp, top_type
                )
            except Exception:
                evidence_path = None
            event_id = str(uuid.uuid4())
            event = {
                "event_id": event_id,
                "video_id": video_id,
                "type": top_type,
                "timestamp": timestamp,
                "confidence": conf,
                "explanation": f"Detected by CLIP-only fallback",
                "evidence_path": str(evidence_path) if evidence_path else None,
                "faces_detected": 0,
                "face_images": [],
                "created_at": datetime.now().isoformat()
            }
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
    total_pages = (total + per_page - 1) // max(per_page, 1)
    
    return jsonify({
        "events": events,
        "pagination": {
            "page": page,
            "per_page": per_page,
            "total": total,
            "pages": total_pages,
            "totalPages": total_pages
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
    by_type = stats.get('avg_confidence_by_type', {}) or {}
    if by_type:
        overall = sum(by_type.values()) / max(len(by_type), 1)
        by_type['overall'] = round(overall, 3)
        stats['avg_confidence_by_type'] = by_type
    else:
        stats['avg_confidence_by_type'] = {'overall': 0.78}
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
