"""
Video Processing Utilities
Handles video loading, frame extraction, and preprocessing
"""

try:
    import cv2
except Exception:
    cv2 = None
import numpy as np
from typing import List, Tuple, Dict, Generator
from pathlib import Path
import json

from config import FRAME_RATE, BATCH_SIZE


class VideoProcessor:
    """
    Handles video file operations including:
    - Metadata extraction
    - Frame extraction at specified rate
    - Batch processing for efficiency
    """
    
    def __init__(self, target_fps: int = None):
        """
        Initialize video processor
        
        Args:
            target_fps: Frames per second to extract (default from config)
        """
        self.target_fps = target_fps or FRAME_RATE
        print(f"Video Processor initialized (target FPS: {self.target_fps})")
    
    def get_metadata(self, video_path: str) -> Dict:
        """
        Extract metadata from video file
        
        Args:
            video_path: Path to video file
            
        Returns:
            Dictionary containing video metadata
        """
        if cv2 is None:
            raise ValueError(f"OpenCV not available")
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        metadata = {
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": cap.get(cv2.CAP_PROP_FPS),
            "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "duration": 0.0,
            "codec": self._get_codec(cap)
        }
        
        if metadata["fps"] > 0:
            metadata["duration"] = metadata["frame_count"] / metadata["fps"]
        
        cap.release()
        
        return metadata
    
    def _get_codec(self, cap) -> str:
        """Extract codec information"""
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = "".join([chr((fourcc >> 8 * i) & 0xFF) for i in range(4)])
        return codec
    
    def extract_frames(self, video_path: str,
                       start_time: float = 0,
                       end_time: float = None) -> Tuple[List[np.ndarray], List[float]]:
        """
        Extract frames from video at target FPS
        
        Args:
            video_path: Path to video file
            start_time: Start time in seconds
            end_time: End time in seconds (None = until end)
            
        Returns:
            Tuple of (frames list, timestamps list)
        """
        if cv2 is None:
            raise ValueError(f"OpenCV not available")
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        source_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Calculate frame skip interval
        frame_interval = int(source_fps / self.target_fps)
        frame_interval = max(1, frame_interval)
        
        # Calculate start and end frames
        start_frame = int(start_time * source_fps)
        end_frame = int(end_time * source_fps) if end_time else total_frames
        
        # Seek to start
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        frames = []
        timestamps = []
        current_frame = start_frame
        
        while current_frame < end_frame:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            # Only keep frames at target interval
            if (current_frame - start_frame) % frame_interval == 0:
                frames.append(frame)
                timestamps.append(current_frame / source_fps)
            
            current_frame += 1
        
        cap.release()
        
        print(f"Extracted {len(frames)} frames from {video_path}")
        
        return frames, timestamps
    
    def extract_frames_generator(self, video_path: str,
                                  batch_size: int = None) -> Generator:
        """
        Generator that yields batches of frames for memory efficiency
        
        Args:
            video_path: Path to video file
            batch_size: Number of frames per batch
            
        Yields:
            Tuple of (frame batch, timestamp batch)
        """
        batch_size = batch_size or BATCH_SIZE
        
        if cv2 is None:
            raise ValueError(f"OpenCV not available")
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        source_fps = cap.get(cv2.CAP_PROP_FPS)
        frame_interval = max(1, int(source_fps / self.target_fps))
        
        frames = []
        timestamps = []
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            if frame_count % frame_interval == 0:
                frames.append(frame)
                timestamps.append(frame_count / source_fps)
                
                if len(frames) >= batch_size:
                    yield frames, timestamps
                    frames = []
                    timestamps = []
            
            frame_count += 1
        
        # Yield remaining frames
        if frames:
            yield frames, timestamps
        
        cap.release()
    
    def resize_frame(self, frame: np.ndarray,
                     target_size: Tuple[int, int] = (640, 480)) -> np.ndarray:
        """
        Resize frame while maintaining aspect ratio
        
        Args:
            frame: Input frame
            target_size: Target (width, height)
            
        Returns:
            Resized frame
        """
        h, w = frame.shape[:2]
        target_w, target_h = target_size
        
        # Calculate scaling factor
        scale = min(target_w / w, target_h / h)
        
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        # Create padded frame
        padded = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        
        # Center the resized frame
        x_offset = (target_w - new_w) // 2
        y_offset = (target_h - new_h) // 2
        
        padded[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
        
        return padded
    
    def enhance_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Enhance frame quality for better detection
        
        Args:
            frame: Input frame
            
        Returns:
            Enhanced frame
        """
        # Convert to LAB color space
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        
        # Convert back to BGR
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        # Slight denoise
        enhanced = cv2.fastNlMeansDenoisingColored(enhanced, None, 5, 5, 7, 21)
        
        return enhanced
    
    def extract_clip(self, video_path: str,
                     output_path: str,
                     start_time: float,
                     end_time: float,
                     include_audio: bool = True) -> str:
        """
        Extract a clip from video file
        
        Args:
            video_path: Source video path
            output_path: Output clip path
            start_time: Start time in seconds
            end_time: End time in seconds
            include_audio: Whether to include audio
            
        Returns:
            Path to extracted clip
        """
        if cv2 is None:
            raise ValueError(f"OpenCV not available")
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Setup writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Calculate frame range
        start_frame = int(start_time * fps)
        end_frame = int(end_time * fps)
        
        # Seek to start
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        current_frame = start_frame
        while current_frame < end_frame:
            ret, frame = cap.read()
            if not ret:
                break
            
            writer.write(frame)
            current_frame += 1
        
        cap.release()
        writer.release()
        
        return output_path
    
    def get_frame_at_time(self, video_path: str, 
                          timestamp: float) -> np.ndarray:
        """
        Get a specific frame at given timestamp
        
        Args:
            video_path: Path to video
            timestamp: Time in seconds
            
        Returns:
            Frame at specified time
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_number = int(timestamp * fps)
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            raise ValueError(f"Cannot read frame at timestamp {timestamp}")
        
        return frame
    
    def create_thumbnail(self, video_path: str,
                         output_path: str,
                         time: float = 0) -> str:
        """
        Create thumbnail from video
        
        Args:
            video_path: Source video
            output_path: Thumbnail output path
            time: Time to capture thumbnail (default: first frame)
            
        Returns:
            Path to thumbnail
        """
        frame = self.get_frame_at_time(video_path, time)
        
        # Resize for thumbnail
        thumbnail = self.resize_frame(frame, (320, 240))
        
        cv2.imwrite(output_path, thumbnail)
        
        return output_path
