"""
Database Management Module
Handles event logging and persistence using SQLite
"""

import sqlite3
import json
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from pathlib import Path
from contextlib import contextmanager

from config import DATABASE_DIR


class DatabaseManager:
    """
    SQLite-based database manager for storing:
    - Video records
    - Anomaly events
    - System logs
    - Statistics
    """
    
    def __init__(self, db_path: str = None):
        """
        Initialize database manager
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path or str(DATABASE_DIR / "events.db")
        self._init_database()
        print(f"Database initialized: {self.db_path}")
    
    def _init_database(self):
        """Create database tables if they don't exist"""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # Videos table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS videos (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    width INTEGER,
                    height INTEGER,
                    fps REAL,
                    duration REAL,
                    frame_count INTEGER,
                    status TEXT DEFAULT 'uploaded',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    processed_at TIMESTAMP,
                    metadata TEXT
                )
            ''')
            
            # Events table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS events (
                    id TEXT PRIMARY KEY,
                    video_id TEXT NOT NULL,
                    type TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    confidence REAL NOT NULL,
                    explanation TEXT,
                    evidence_path TEXT,
                    faces_detected INTEGER DEFAULT 0,
                    face_images TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    reviewed BOOLEAN DEFAULT FALSE,
                    reviewed_by TEXT,
                    reviewed_at TIMESTAMP,
                    notes TEXT,
                    FOREIGN KEY (video_id) REFERENCES videos(id)
                )
            ''')
            
            # System logs table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS system_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    level TEXT NOT NULL,
                    message TEXT NOT NULL,
                    component TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # Create indexes
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_events_video ON events(video_id)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_events_type ON events(type)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_events_created ON events(created_at)')
            
            conn.commit()
    
    @contextmanager
    def _get_connection(self):
        """Context manager for database connections"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()
    
    # Video operations
    
    def create_video_record(self, video_id: str, filename: str, 
                            metadata: Dict) -> Dict:
        """Create a new video record"""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO videos (id, filename, width, height, fps, 
                                   duration, frame_count, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                video_id,
                filename,
                metadata.get('width'),
                metadata.get('height'),
                metadata.get('fps'),
                metadata.get('duration'),
                metadata.get('frame_count'),
                json.dumps(metadata)
            ))
            conn.commit()
        
        return self.get_video(video_id)
    
    def get_video(self, video_id: str) -> Optional[Dict]:
        """Get video record by ID"""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT * FROM videos WHERE id = ?', (video_id,))
            row = cursor.fetchone()
            
            if row:
                return dict(row)
            return None
    
    def update_video_status(self, video_id: str, status: str):
        """Update video processing status"""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            if status == 'completed':
                cursor.execute('''
                    UPDATE videos SET status = ?, processed_at = ?
                    WHERE id = ?
                ''', (status, datetime.now().isoformat(), video_id))
            else:
                cursor.execute('''
                    UPDATE videos SET status = ? WHERE id = ?
                ''', (status, video_id))
            
            conn.commit()
    
    def get_videos(self, page: int = 1, per_page: int = 20) -> List[Dict]:
        """Get paginated list of videos"""
        offset = (page - 1) * per_page
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT * FROM videos 
                ORDER BY created_at DESC 
                LIMIT ? OFFSET ?
            ''', (per_page, offset))
            
            return [dict(row) for row in cursor.fetchall()]
    
    # Event operations
    
    def create_event(self, event: Dict) -> Dict:
        """Create a new anomaly event record"""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO events (id, video_id, type, timestamp, confidence,
                                   explanation, evidence_path, faces_detected,
                                   face_images, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                event['event_id'],
                event['video_id'],
                event['type'],
                event['timestamp'],
                event['confidence'],
                event.get('explanation'),
                event.get('evidence_path'),
                event.get('faces_detected', 0),
                json.dumps(event.get('face_images', [])),
                event.get('created_at', datetime.now().isoformat())
            ))
            conn.commit()
        
        return self.get_event(event['event_id'])
    
    def get_event(self, event_id: str) -> Optional[Dict]:
        """Get event by ID"""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT * FROM events WHERE id = ?', (event_id,))
            row = cursor.fetchone()
            
            if row:
                event = dict(row)
                if event.get('face_images'):
                    event['face_images'] = json.loads(event['face_images'])
                return event
            return None
    
    def get_events(self, page: int = 1, per_page: int = 20,
                   event_type: str = None) -> List[Dict]:
        """Get paginated list of events"""
        offset = (page - 1) * per_page
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            if event_type:
                cursor.execute('''
                    SELECT * FROM events 
                    WHERE type = ?
                    ORDER BY created_at DESC 
                    LIMIT ? OFFSET ?
                ''', (event_type, per_page, offset))
            else:
                cursor.execute('''
                    SELECT * FROM events 
                    ORDER BY created_at DESC 
                    LIMIT ? OFFSET ?
                ''', (per_page, offset))
            
            events = []
            for row in cursor.fetchall():
                event = dict(row)
                if event.get('face_images'):
                    event['face_images'] = json.loads(event['face_images'])
                events.append(event)
            
            return events
    
    def get_events_count(self, event_type: str = None) -> int:
        """Get total count of events"""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            if event_type:
                cursor.execute(
                    'SELECT COUNT(*) FROM events WHERE type = ?',
                    (event_type,)
                )
            else:
                cursor.execute('SELECT COUNT(*) FROM events')
            
            return cursor.fetchone()[0]
    
    def get_events_by_video(self, video_id: str) -> List[Dict]:
        """Get all events for a specific video"""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT * FROM events 
                WHERE video_id = ?
                ORDER BY timestamp ASC
            ''', (video_id,))
            
            events = []
            for row in cursor.fetchall():
                event = dict(row)
                if event.get('face_images'):
                    event['face_images'] = json.loads(event['face_images'])
                events.append(event)
            
            return events
    
    def mark_event_reviewed(self, event_id: str, reviewer: str,
                            notes: str = None):
        """Mark an event as reviewed"""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                UPDATE events 
                SET reviewed = TRUE, reviewed_by = ?, 
                    reviewed_at = ?, notes = ?
                WHERE id = ?
            ''', (reviewer, datetime.now().isoformat(), notes, event_id))
            conn.commit()
    
    # Statistics
    
    def get_statistics(self) -> Dict:
        """Get system statistics"""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            stats = {}
            
            # Total videos
            cursor.execute('SELECT COUNT(*) FROM videos')
            stats['total_videos'] = cursor.fetchone()[0]
            
            # Total events
            cursor.execute('SELECT COUNT(*) FROM events')
            stats['total_events'] = cursor.fetchone()[0]
            
            # Events by type
            cursor.execute('''
                SELECT type, COUNT(*) as count 
                FROM events 
                GROUP BY type
            ''')
            stats['events_by_type'] = {
                row['type']: row['count'] 
                for row in cursor.fetchall()
            }
            
            # Unreviewed events
            cursor.execute('SELECT COUNT(*) FROM events WHERE reviewed = FALSE')
            stats['unreviewed_events'] = cursor.fetchone()[0]
            
            # Average confidence by type
            cursor.execute('''
                SELECT type, AVG(confidence) as avg_conf 
                FROM events 
                GROUP BY type
            ''')
            stats['avg_confidence_by_type'] = {
                row['type']: round(row['avg_conf'], 3)
                for row in cursor.fetchall()
            }
            
            # Events in last 24 hours
            yesterday = (datetime.now() - timedelta(days=1)).isoformat()
            cursor.execute('''
                SELECT COUNT(*) FROM events 
                WHERE created_at > ?
            ''', (yesterday,))
            stats['events_last_24h'] = cursor.fetchone()[0]
            
            # Events in last 7 days
            last_week = (datetime.now() - timedelta(days=7)).isoformat()
            cursor.execute('''
                SELECT COUNT(*) FROM events 
                WHERE created_at > ?
            ''', (last_week,))
            stats['events_last_7d'] = cursor.fetchone()[0]
            
            return stats
    
    # System logging
    
    def log(self, level: str, message: str, component: str = None):
        """Add a system log entry"""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO system_logs (level, message, component)
                VALUES (?, ?, ?)
            ''', (level, message, component))
            conn.commit()
    
    def get_logs(self, level: str = None, limit: int = 100) -> List[Dict]:
        """Get recent system logs"""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            if level:
                cursor.execute('''
                    SELECT * FROM system_logs 
                    WHERE level = ?
                    ORDER BY created_at DESC 
                    LIMIT ?
                ''', (level, limit))
            else:
                cursor.execute('''
                    SELECT * FROM system_logs 
                    ORDER BY created_at DESC 
                    LIMIT ?
                ''', (limit,))
            
            return [dict(row) for row in cursor.fetchall()]
    
    def cleanup_old_data(self, days: int = 30):
        """Remove data older than specified days"""
        cutoff = (datetime.now() - timedelta(days=days)).isoformat()
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # Delete old events
            cursor.execute(
                'DELETE FROM events WHERE created_at < ?',
                (cutoff,)
            )
            deleted_events = cursor.rowcount
            
            # Delete old logs
            cursor.execute(
                'DELETE FROM system_logs WHERE created_at < ?',
                (cutoff,)
            )
            deleted_logs = cursor.rowcount
            
            conn.commit()
            
            return {
                'deleted_events': deleted_events,
                'deleted_logs': deleted_logs
            }