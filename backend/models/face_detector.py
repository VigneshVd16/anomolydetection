"""
Face Detection Module (NO Face Recognition)
Detects and extracts face regions for evidence purposes only
Privacy-preserving: Does NOT identify individuals
"""

import importlib
try:
    import cv2
except Exception:
    cv2 = None
import numpy as np
# Dynamically import MediaPipe if present
try:
    mp = importlib.import_module("mediapipe")
except Exception:  # pragma: no cover - optional dependency
    mp = None  # type: ignore
from typing import List, Tuple, Optional
from dataclasses import dataclass
from config import FACE_DETECTION_CONFIDENCE, FACE_MIN_SIZE


@dataclass
class DetectedFace:
    """Represents a detected face region"""
    bounding_box: Tuple[int, int, int, int]  # x, y, width, height
    confidence: float
    image: np.ndarray  # Cropped face image
    landmarks: Optional[List[Tuple[float, float]]] = None


class FaceDetector:
    """
    Privacy-preserving face detection using MediaPipe.
    
    IMPORTANT: This module ONLY detects faces - it does NOT perform
    face recognition or identification. This is intentional for privacy.
    
    Face images are extracted solely for:
    1. Evidence documentation
    2. Allowing human administrators to review incidents
    3. Generating anonymized/blurred evidence if required
    """

    def __init__(self, min_confidence: float = None):
        """
        Initialize MediaPipe Face Detection
        
        Args:
            min_confidence: Minimum detection confidence threshold
        """
        self.min_confidence = min_confidence or FACE_DETECTION_CONFIDENCE

        # If MediaPipe not available, operate in degraded mode
        if mp is None or cv2 is None:
            print("MediaPipe not available; using dummy FaceDetector (no faces will be detected)")
            self.detector = None
            return

        self.mp_face_detection = mp.solutions.face_detection
        self.mp_drawing = mp.solutions.drawing_utils

        self.detector = self.mp_face_detection.FaceDetection(
            model_selection=1,  # 0 for short-range, 1 for full-range
            min_detection_confidence=self.min_confidence
        )

        print(f"Face Detector initialized (confidence threshold: {self.min_confidence})")
        print("NOTE: This is detection only - NO face recognition is performed")
    
    def detect(self, frame: np.ndarray) -> List[DetectedFace]:
        """
        Detect all faces in a frame
        
        Args:
            frame: OpenCV BGR frame
            
        Returns:
            List of DetectedFace objects
        """
        # If detector not available, return empty list
        if self.detector is None:
            return []

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame.shape[:2]

        # Process frame
        results = self.detector.process(rgb_frame)

        faces = []

        if results and getattr(results, 'detections', None):
            for detection in results.detections:
                # Get bounding box
                bbox = detection.location_data.relative_bounding_box

                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                width = int(bbox.width * w)
                height = int(bbox.height * h)

                # Ensure valid bounds
                x = max(0, x)
                y = max(0, y)
                width = min(width, w - x)
                height = min(height, h - y)

                # Skip if too small
                if width < FACE_MIN_SIZE[0] or height < FACE_MIN_SIZE[1]:
                    continue

                # Extract face image with padding
                padding = int(min(width, height) * 0.2)
                x_pad = max(0, x - padding)
                y_pad = max(0, y - padding)
                w_pad = min(w, x + width + padding)
                h_pad = min(h, y + height + padding)

                face_image = frame[y_pad:h_pad, x_pad:w_pad].copy()

                # Get facial landmarks if available
                landmarks = None
                if getattr(detection.location_data, 'relative_keypoints', None):
                    landmarks = [
                        (int(kp.x * w), int(kp.y * h))
                        for kp in detection.location_data.relative_keypoints
                    ]

                faces.append(DetectedFace(
                    bounding_box=(x, y, width, height),
                    confidence=(detection.score[0] if getattr(detection, 'score', None) else 0.0),
                    image=face_image,
                    landmarks=landmarks
                ))

        return faces
    
    def detect_batch(self, frames: List[np.ndarray]) -> List[List[DetectedFace]]:
        """
        Detect faces in multiple frames
        
        Args:
            frames: List of OpenCV BGR frames
            
        Returns:
            List of face detection results for each frame
        """
        return [self.detect(frame) for frame in frames]
    
    def get_best_face(self, faces: List[DetectedFace]) -> Optional[DetectedFace]:
        """
        Get the best quality face from a list
        
        Args:
            faces: List of detected faces
            
        Returns:
            Best quality face or None
        """
        if not faces:
            return None
        
        # Score based on confidence and size
        def face_score(face: DetectedFace) -> float:
            area = face.bounding_box[2] * face.bounding_box[3]
            return face.confidence * np.sqrt(area)
        
        return max(faces, key=face_score)
    
    def blur_face(self, frame: np.ndarray, face: DetectedFace, 
                  blur_strength: int = 31) -> np.ndarray:
        """
        Blur a detected face for privacy
        
        Args:
            frame: Original frame
            face: Detected face to blur
            blur_strength: Gaussian blur kernel size
            
        Returns:
            Frame with blurred face
        """
        output = frame.copy()
        x, y, w, h = face.bounding_box
        
        # Extract face region
        face_region = output[y:y+h, x:x+w]
        
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(face_region, (blur_strength, blur_strength), 0)
        
        # Replace with blurred version
        output[y:y+h, x:x+w] = blurred
        
        return output
    
    def blur_all_faces(self, frame: np.ndarray, 
                       blur_strength: int = 31) -> np.ndarray:
        """
        Detect and blur all faces in a frame
        
        Args:
            frame: Original frame
            blur_strength: Gaussian blur kernel size
            
        Returns:
            Frame with all faces blurred
        """
        faces = self.detect(frame)
        output = frame.copy()
        
        for face in faces:
            output = self.blur_face(output, face, blur_strength)
        
        return output
    
    def pixelate_face(self, frame: np.ndarray, face: DetectedFace,
                      pixel_size: int = 10) -> np.ndarray:
        """
        Pixelate a detected face for privacy
        
        Args:
            frame: Original frame
            face: Detected face to pixelate
            pixel_size: Size of pixelation blocks
            
        Returns:
            Frame with pixelated face
        """
        output = frame.copy()
        x, y, w, h = face.bounding_box
        
        # Extract face region
        face_region = output[y:y+h, x:x+w]
        
        # Downscale then upscale for pixelation effect
        small = cv2.resize(face_region, (w // pixel_size, h // pixel_size),
                          interpolation=cv2.INTER_LINEAR)
        pixelated = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        
        # Replace with pixelated version
        output[y:y+h, x:x+w] = pixelated
        
        return output
    
    def draw_detection(self, frame: np.ndarray, face: DetectedFace,
                       color: Tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
        """
        Draw detection box on frame
        
        Args:
            frame: Original frame
            face: Detected face
            color: Box color (BGR)
            
        Returns:
            Frame with drawn detection
        """
        output = frame.copy()
        x, y, w, h = face.bounding_box
        
        # Draw rectangle
        cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)
        
        # Draw confidence
        label = f"Face: {face.confidence:.2f}"
        cv2.putText(output, label, (x, y - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Draw landmarks if available
        if face.landmarks:
            for lx, ly in face.landmarks:
                cv2.circle(output, (lx, ly), 2, (0, 0, 255), -1)
        
        return output
    
    def save_face_image(self, face: DetectedFace, output_path: str,
                        anonymize: bool = False) -> str:
        """
        Save extracted face image
        
        Args:
            face: Detected face
            output_path: Path to save image
            anonymize: Whether to blur the saved face
            
        Returns:
            Path to saved image
        """
        image = face.image.copy()
        
        if anonymize:
            # Apply blur to saved image
            image = cv2.GaussianBlur(image, (21, 21), 0)
        
        cv2.imwrite(output_path, image)
        return output_path
    
    def close(self):
        """Release resources"""
        self.detector.close()


# Privacy statement for documentation
PRIVACY_STATEMENT = """
================================================================================
PRIVACY NOTICE - FACE DETECTION MODULE
================================================================================

This face detection module is designed with privacy as a core principle:

1. NO FACE RECOGNITION: This module detects the presence and location of faces
   but does NOT identify individuals. There is no face embedding, matching,
   or identification functionality.

2. PURPOSE: Face detection is used solely for:
   - Documenting incidents for human review
   - Generating anonymized evidence when required
   - Enabling administrators to assess situations

3. DATA HANDLING:
   - Face images are stored temporarily for incident documentation
   - Built-in functions allow face blurring/pixelation for reports
   - No biometric templates or face encodings are created or stored

4. COMPLIANCE: This design helps comply with privacy regulations by avoiding
   automated identification of individuals through facial recognition.

================================================================================
"""
