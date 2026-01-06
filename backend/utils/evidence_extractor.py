"""
Evidence Extraction Module
Extracts and packages anomaly evidence for review
"""

import os
try:
    import cv2
except Exception:
    cv2 = None
import json
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from datetime import datetime
import zipfile

from config import EVIDENCE_DIR, EVIDENCE_PADDING, EVIDENCE_FORMAT, BLUR_FACES_IN_LOGS
from utils.video_processor import VideoProcessor
from models.face_detector import FaceDetector


class EvidenceExtractor:
    """
    Extracts evidence packages for detected anomalies including:
    - Video clips around the anomaly
    - Key frame images
    - Face crops (optionally anonymized)
    - Metadata and explanations
    """
    
    def __init__(self, 
                 video_processor: VideoProcessor = None,
                 face_detector: FaceDetector = None):
        """
        Initialize evidence extractor
        
        Args:
            video_processor: Video processing utility
            face_detector: Face detection module
        """
        self.video_processor = video_processor or VideoProcessor()
        self.face_detector = face_detector or FaceDetector()
        
        # Ensure evidence directory exists
        EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
        
        print("Evidence Extractor initialized")
    
    def extract(self,
                video_path: str,
                video_id: str,
                timestamp: float,
                anomaly_type: str,
                padding: float = None) -> Path:
        """
        Extract evidence clip around anomaly timestamp
        
        Args:
            video_path: Source video path
            video_id: Video identifier
            timestamp: Anomaly timestamp in seconds
            anomaly_type: Type of anomaly
            padding: Seconds before/after to include
            
        Returns:
            Path to evidence clip
        """
        padding = padding or EVIDENCE_PADDING
        
        # Get video metadata
        metadata = self.video_processor.get_metadata(video_path)
        duration = metadata['duration']
        
        # Calculate clip boundaries
        start_time = max(0, timestamp - padding)
        end_time = min(duration, timestamp + padding)
        
        # Generate unique filename
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{video_id}_{anomaly_type}_{timestamp_str}.{EVIDENCE_FORMAT}"
        output_path = EVIDENCE_DIR / filename
        
        # Extract clip
        self.video_processor.extract_clip(
            video_path,
            str(output_path),
            start_time,
            end_time
        )
        
        print(f"Evidence extracted: {output_path}")
        
        return output_path
    
    def extract_full_package(self,
                             video_path: str,
                             video_id: str,
                             anomaly: Dict,
                             anonymize_faces: bool = None) -> Dict:
        """
        Create complete evidence package with all artifacts
        
        Args:
            video_path: Source video path
            video_id: Video identifier
            anomaly: Anomaly detection result
            anonymize_faces: Whether to blur faces in evidence
            
        Returns:
            Dictionary with paths to all evidence artifacts
        """
        anonymize = anonymize_faces if anonymize_faces is not None else BLUR_FACES_IN_LOGS
        
        timestamp = anomaly['timestamp']
        anomaly_type = anomaly['type']
        
        # Create package directory
        package_id = f"{video_id}_{anomaly_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        package_dir = EVIDENCE_DIR / package_id
        package_dir.mkdir(parents=True, exist_ok=True)
        
        package = {
            "package_id": package_id,
            "video_id": video_id,
            "anomaly_type": anomaly_type,
            "timestamp": timestamp,
            "created_at": datetime.now().isoformat(),
            "artifacts": {}
        }
        
        # 1. Extract video clip
        clip_path = package_dir / f"clip.{EVIDENCE_FORMAT}"
        metadata = self.video_processor.get_metadata(video_path)
        start_time = max(0, timestamp - EVIDENCE_PADDING)
        end_time = min(metadata['duration'], timestamp + EVIDENCE_PADDING)
        
        self.video_processor.extract_clip(
            video_path, str(clip_path), start_time, end_time
        )
        package["artifacts"]["video_clip"] = str(clip_path)
        
        # 2. Extract key frame
        key_frame = self.video_processor.get_frame_at_time(video_path, timestamp)
        
        # Process faces if needed
        faces = self.face_detector.detect(key_frame)
        
        if anonymize and faces:
            key_frame = self.face_detector.blur_all_faces(key_frame)
        
        key_frame_path = package_dir / "key_frame.jpg"
        cv2.imwrite(str(key_frame_path), key_frame)
        package["artifacts"]["key_frame"] = str(key_frame_path)
        
        # 3. Extract face crops
        face_crops = []
        for i, face in enumerate(faces[:5]):  # Max 5 faces
            face_path = package_dir / f"face_{i}.jpg"
            
            if anonymize:
                # Save blurred version
                blurred = cv2.GaussianBlur(face.image, (21, 21), 0)
                cv2.imwrite(str(face_path), blurred)
            else:
                cv2.imwrite(str(face_path), face.image)
            
            face_crops.append({
                "path": str(face_path),
                "confidence": face.confidence,
                "bounding_box": face.bounding_box
            })
        
        package["artifacts"]["face_crops"] = face_crops
        package["faces_detected"] = len(faces)
        
        # 4. Create annotated frame
        annotated = self._create_annotated_frame(key_frame, anomaly, faces)
        annotated_path = package_dir / "annotated_frame.jpg"
        cv2.imwrite(str(annotated_path), annotated)
        package["artifacts"]["annotated_frame"] = str(annotated_path)
        
        # 5. Save metadata
        metadata_path = package_dir / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump({
                **package,
                "anomaly_details": anomaly,
                "video_metadata": metadata
            }, f, indent=2, default=str)
        package["artifacts"]["metadata"] = str(metadata_path)
        
        # 6. Create thumbnail
        thumbnail_path = package_dir / "thumbnail.jpg"
        thumbnail = self.video_processor.resize_frame(key_frame, (320, 240))
        cv2.imwrite(str(thumbnail_path), thumbnail)
        package["artifacts"]["thumbnail"] = str(thumbnail_path)
        
        return package
    
    def _create_annotated_frame(self,
                                 frame: np.ndarray,
                                 anomaly: Dict,
                                 faces: List) -> np.ndarray:
        """Create frame with annotations showing detection results"""
        annotated = frame.copy()
        h, w = annotated.shape[:2]
        
        # Add semi-transparent overlay for text background
        overlay = annotated.copy()
        cv2.rectangle(overlay, (0, 0), (w, 80), (0, 0, 0), -1)
        annotated = cv2.addWeighted(overlay, 0.5, annotated, 0.5, 0)
        
        # Add anomaly type and confidence
        text = f"{anomaly['type'].upper()} - Confidence: {anomaly['confidence']:.1%}"
        cv2.putText(annotated, text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        # Add timestamp
        timestamp_text = f"Time: {anomaly['timestamp']:.2f}s"
        cv2.putText(annotated, timestamp_text, (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # Draw face detection boxes
        for face in faces:
            x, y, fw, fh = face.bounding_box
            cv2.rectangle(annotated, (x, y), (x + fw, y + fh), (0, 255, 0), 2)
            cv2.putText(annotated, f"Face: {face.confidence:.2f}",
                       (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        return annotated
    
    def create_summary_video(self,
                             video_path: str,
                             anomalies: List[Dict],
                             output_path: str) -> str:
        """
        Create summary video showing all anomaly moments
        
        Args:
            video_path: Source video
            anomalies: List of detected anomalies
            output_path: Output path for summary video
            
        Returns:
            Path to summary video
        """
        if not anomalies:
            return None
        
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Sort anomalies by timestamp
        sorted_anomalies = sorted(anomalies, key=lambda x: x['timestamp'])
        
        for anomaly in sorted_anomalies:
            timestamp = anomaly['timestamp']
            start_time = max(0, timestamp - 2)
            end_time = timestamp + 2
            
            start_frame = int(start_time * fps)
            end_frame = int(end_time * fps)
            
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            
            current = start_frame
            while current < end_frame:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Add annotation
                annotated = self._add_quick_annotation(frame, anomaly)
                writer.write(annotated)
                current += 1
            
            # Add transition frame
            transition = np.zeros((height, width, 3), dtype=np.uint8)
            cv2.putText(transition, "---", (width//2 - 30, height//2),
                       cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
            for _ in range(int(fps * 0.5)):  # 0.5 second transition
                writer.write(transition)
        
        cap.release()
        writer.release()
        
        return output_path
    
    def _add_quick_annotation(self, frame: np.ndarray, anomaly: Dict) -> np.ndarray:
        """Add quick annotation to frame"""
        annotated = frame.copy()
        
        # Red banner at top
        cv2.rectangle(annotated, (0, 0), (frame.shape[1], 40), (0, 0, 180), -1)
        
        text = f"⚠ {anomaly['type'].upper()} ({anomaly['confidence']:.0%})"
        cv2.putText(annotated, text, (10, 28),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return annotated
    
    def export_package_zip(self, package: Dict) -> str:
        """
        Export evidence package as ZIP file
        
        Args:
            package: Evidence package dictionary
            
        Returns:
            Path to ZIP file
        """
        package_dir = Path(package["artifacts"]["metadata"]).parent
        zip_path = package_dir.with_suffix('.zip')
        
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for root, dirs, files in os.walk(package_dir):
                for file in files:
                    file_path = Path(root) / file
                    arcname = file_path.relative_to(package_dir)
                    zipf.write(file_path, arcname)
        
        return str(zip_path)
