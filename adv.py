import os
import cv2
import json
import math
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO
from datetime import datetime
from collections import defaultdict, deque
import torch
import logging

# Configuration
VIDEO_PATH = r"C:\Users\lenovo\OneDrive\Desktop\final year project\student_tracking_project\input_videos\B201_20250528143555.avi"
OUT_DIR = "person_clips_fixed"
CLIP_DURATION = 10  # seconds
MIN_CONFIDENCE = 0.5  # Higher threshold for quality
MIN_PERSON_PIXELS = 1200  # Minimum pixels for valid detection
MAX_TRACKING_DISTANCE = 100  # Reduced for stationary camera
MIN_TRACK_FRAMES = 30  # Minimum frames to create clip
TARGET_CROP_SIZE = (256, 256)  # Fixed output size for consistency

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class StationaryPersonTracker:
    """Optimized tracker for stationary camera with smooth output"""
    
    def __init__(self):
        try:
            self.model = YOLO('yolov8n-seg.pt')
            logger.info("Loaded YOLOv8n-seg model")
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            raise
            
        self.tracks = {}
        self.next_track_id = 0
        self.frame_count = 0
        
    def detect_persons(self, frame):
        """Clean person detection without problematic parameters"""
        try:
            # Remove augment parameter and other problematic settings
            results = self.model.predict(
                frame,
                classes=[0],  # Person class only
                conf=MIN_CONFIDENCE,
                iou=0.5,
                verbose=False,
                device='cuda' if torch.cuda.is_available() else 'cpu',
                half=False,  # Disable half precision for stability
                save=False,
                show=False
            )[0]
            
            persons = []
            if results.boxes is not None and len(results.boxes) > 0:
                boxes = results.boxes.data.cpu().numpy()
                
                for box in boxes:
                    x1, y1, x2, y2, conf, cls = box
                    
                    # Calculate properties
                    width = x2 - x1
                    height = y2 - y1
                    area = width * height
                    aspect_ratio = height / width if width > 0 else 0
                    
                    # Strict filtering for quality
                    if (area >= MIN_PERSON_PIXELS and 
                        aspect_ratio > 1.2 and  # Person should be tall
                        aspect_ratio < 4.0 and  # But not too tall
                        width > 30 and height > 60):  # Minimum dimensions
                        
                        person = {
                            'bbox': [int(x1), int(y1), int(x2), int(y2)],
                            'center': [(x1 + x2) / 2, (y1 + y2) / 2],
                            'confidence': float(conf),
                            'area': float(area),
                            'width': float(width),
                            'height': float(height)
                        }
                        persons.append(person)
            
            return persons
            
        except Exception as e:
            logger.warning(f"Detection failed: {e}")
            return []
    
    def update_tracks(self, persons):
        """Simple tracking optimized for stationary camera"""
        self.frame_count += 1
        
        if not self.tracks:
            # Initialize tracks
            for person in persons:
                self.tracks[self.next_track_id] = {
                    'person': person,
                    'last_frame': self.frame_count,
                    'start_frame': self.frame_count,
                    'positions': deque([person['center']], maxlen=50),
                    'bboxes': deque([person['bbox']], maxlen=50),
                    'confidences': deque([person['confidence']], maxlen=20),
                    'lost_count': 0,
                    'stable': False
                }
                self.next_track_id += 1
            return list(self.tracks.keys())
        
        # Get active tracks
        active_tracks = [tid for tid, track in self.tracks.items() 
                        if track['lost_count'] < 15]
        
        if not persons:
            # No detections - increment lost count
            for track_id in active_tracks:
                self.tracks[track_id]['lost_count'] += 1
            return []
        
        if not active_tracks:
            # No active tracks, create new
            for person in persons:
                self.tracks[self.next_track_id] = {
                    'person': person,
                    'last_frame': self.frame_count,
                    'start_frame': self.frame_count,
                    'positions': deque([person['center']], maxlen=50),
                    'bboxes': deque([person['bbox']], maxlen=50),
                    'confidences': deque([person['confidence']], maxlen=20),
                    'lost_count': 0,
                    'stable': False
                }
                self.next_track_id += 1
            return list(range(self.next_track_id - len(persons), self.next_track_id))
        
        # Simple assignment based on distance
        assignments = []
        used_persons = set()
        
        for track_id in active_tracks:
            track = self.tracks[track_id]
            last_pos = track['positions'][-1]
            
            best_match = None
            best_distance = float('inf')
            
            for i, person in enumerate(persons):
                if i in used_persons:
                    continue
                    
                distance = math.sqrt(
                    (last_pos[0] - person['center'][0])**2 + 
                    (last_pos[1] - person['center'][1])**2
                )
                
                if distance < MAX_TRACKING_DISTANCE and distance < best_distance:
                    best_distance = distance
                    best_match = i
            
            if best_match is not None:
                person = persons[best_match]
                
                # Update track
                track['person'] = person
                track['last_frame'] = self.frame_count
                track['positions'].append(person['center'])
                track['bboxes'].append(person['bbox'])
                track['confidences'].append(person['confidence'])
                track['lost_count'] = 0
                
                # Mark as stable if has enough history
                if len(track['positions']) >= 30:
                    track['stable'] = True
                
                assignments.append(track_id)
                used_persons.add(best_match)
        
        # Handle unmatched tracks
        for track_id in active_tracks:
            if track_id not in assignments:
                self.tracks[track_id]['lost_count'] += 1
        
        # Create new tracks for unmatched persons
        for i, person in enumerate(persons):
            if i not in used_persons:
                self.tracks[self.next_track_id] = {
                    'person': person,
                    'last_frame': self.frame_count,
                    'start_frame': self.frame_count,
                    'positions': deque([person['center']], maxlen=50),
                    'bboxes': deque([person['bbox']], maxlen=50),
                    'confidences': deque([person['confidence']], maxlen=20),
                    'lost_count': 0,
                    'stable': False
                }
                assignments.append(self.next_track_id)
                self.next_track_id += 1
        
        return assignments
    
    def get_stable_bbox(self, track_id):
        """Get smoothed bbox for stable tracking"""
        if track_id not in self.tracks:
            return None
        
        track = self.tracks[track_id]
        if len(track['bboxes']) < 10:
            return track['person']['bbox']
        
        # Use median of recent bboxes for stability
        recent_bboxes = list(track['bboxes'])[-10:]
        bbox_array = np.array(recent_bboxes)
        median_bbox = np.median(bbox_array, axis=0).astype(int)
        
        return median_bbox.tolist()

def verify_video_robust(video_path):
    """Robust video verification"""
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Cannot open video")
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Validate by reading first frame
    ret, frame = cap.read()
    if ret and frame is not None:
        height, width = frame.shape[:2]
    else:
        cap.release()
        raise ValueError("Cannot read video frames")
    
    cap.release()
    
    logger.info(f"Video: {width}x{height}, {fps} FPS, {frame_count} frames")
    return fps, frame_count, width, height

def calculate_smooth_crop(bboxes_history, frame_width, frame_height, target_size=TARGET_CROP_SIZE):
    """Calculate smooth crop region from bbox history"""
    if not bboxes_history:
        return None
    
    # Use all available history for smoothing
    bbox_array = np.array(bboxes_history)
    
    # Calculate smooth boundaries using weighted average (more recent = higher weight)
    weights = np.exp(np.linspace(-1, 0, len(bbox_array)))
    weights = weights / weights.sum()
    
    smooth_bbox = np.average(bbox_array, axis=0, weights=weights)
    x1, y1, x2, y2 = smooth_bbox.astype(int)
    
    # Calculate current size and center
    current_width = x2 - x1
    current_height = y2 - y1
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    
    # Calculate target crop size maintaining aspect ratio
    target_w, target_h = target_size
    
    # Expand to target size while maintaining person visibility
    expand_w = max(current_width * 1.5, target_w)
    expand_h = max(current_height * 1.5, target_h)
    
    # Center crop around person
    crop_x1 = int(center_x - expand_w / 2)
    crop_y1 = int(center_y - expand_h / 2)
    crop_x2 = int(center_x + expand_w / 2)
    crop_y2 = int(center_y + expand_h / 2)
    
    # Clamp to frame boundaries
    crop_x1 = max(0, crop_x1)
    crop_y1 = max(0, crop_y1)
    crop_x2 = min(frame_width, crop_x2)
    crop_y2 = min(frame_height, crop_y2)
    
    return crop_x1, crop_y1, crop_x2, crop_y2

def create_quality_clips(video_path, fps, total_frames, frame_width, frame_height):
    """Create high-quality person clips with proper codec"""
    
    print("Initializing stationary camera tracker...")
    tracker = StationaryPersonTracker()
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Cannot open video")
    
    # Use proper codec for quality
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # MPEG-4 for quality
    
    frames_per_clip = int(fps * CLIP_DURATION)
    clips_created = 0
    metadata = []
    
    print(f"Creating {CLIP_DURATION}s clips with {frames_per_clip} frames each")
    
    for clip_start in tqdm(range(0, total_frames, frames_per_clip), desc="Processing clips"):
        clip_end = min(clip_start + frames_per_clip, total_frames)
        
        # Track persons throughout this segment
        segment_tracker = StationaryPersonTracker()
        frame_data = {}
        
        # First pass: collect tracking data
        cap.set(cv2.CAP_PROP_POS_FRAMES, clip_start)
        for frame_idx in range(clip_start, clip_end):
            ret, frame = cap.read()
            if not ret:
                break
            
            persons = segment_tracker.detect_persons(frame)
            active_tracks = segment_tracker.update_tracks(persons)
            
            frame_data[frame_idx] = {
                'frame': frame.copy(),
                'tracks': {},
                'persons': persons
            }
            
            # Store current person data for each track
            for track_id in active_tracks:
                if track_id in segment_tracker.tracks:
                    frame_data[frame_idx]['tracks'][track_id] = segment_tracker.tracks[track_id]['person']
        
        # Second pass: create clips for stable tracks
        stable_tracks = {tid: track for tid, track in segment_tracker.tracks.items() 
                        if len(track['bboxes']) >= MIN_TRACK_FRAMES and track.get('stable', False)}
        
        print(f"Segment {clip_start//frames_per_clip + 1}: Creating {len(stable_tracks)} clips")
        
        for track_id, track in stable_tracks.items():
            # Calculate smooth crop region
            all_bboxes = list(track['bboxes'])
            crop_region = calculate_smooth_crop(all_bboxes, frame_width, frame_height)
            
            if crop_region is None:
                continue
            
            crop_x1, crop_y1, crop_x2, crop_y2 = crop_region
            crop_width = crop_x2 - crop_x1
            crop_height = crop_y2 - crop_y1
            
            if crop_width < 50 or crop_height < 50:
                continue
            
            # Create clip
            clip_filename = f"person_{clips_created:04d}_track_{track_id}.mp4"
            clip_path = os.path.join(OUT_DIR, clip_filename)
            
            # Create video writer with proper settings
            out = cv2.VideoWriter(
                clip_path, 
                fourcc, 
                fps, 
                TARGET_CROP_SIZE,  # Fixed output size
                True  # Color
            )
            
            if not out.isOpened():
                print(f"Failed to create {clip_filename}")
                continue
            
            frames_written = 0
            avg_confidence = 0
            
            # Write all frames in clip
            for frame_idx in range(clip_start, clip_end):
                if frame_idx in frame_data:
                    frame = frame_data[frame_idx]['frame']
                    
                    # Extract person region
                    cropped = frame[crop_y1:crop_y2, crop_x1:crop_x2]
                    
                    if cropped.size > 0:
                        # Resize to target size for consistency
                        resized = cv2.resize(cropped, TARGET_CROP_SIZE, interpolation=cv2.INTER_LANCZOS4)
                        out.write(resized)
                        frames_written += 1
                        
                        # Update confidence if person visible
                        if track_id in frame_data[frame_idx]['tracks']:
                            avg_confidence += frame_data[frame_idx]['tracks'][track_id]['confidence']
                    else:
                        # Black frame for missing data
                        black = np.zeros((TARGET_CROP_SIZE[1], TARGET_CROP_SIZE[0], 3), dtype=np.uint8)
                        out.write(black)
            
            out.release()
            
            # Calculate final confidence
            if frames_written > 0:
                avg_confidence /= frames_written
                
                # Save metadata
                metadata.append({
                    'clip_id': clips_created,
                    'filename': clip_filename,
                    'track_id': track_id,
                    'start_frame': clip_start,
                    'end_frame': clip_end - 1,
                    'frames_written': frames_written,
                    'avg_confidence': avg_confidence,
                    'crop_region': crop_region,
                    'output_size': TARGET_CROP_SIZE
                })
                
                clips_created += 1
                print(f"Created {clip_filename} - {frames_written} frames, conf: {avg_confidence:.3f}")
            else:
                # Remove empty file
                if os.path.exists(clip_path):
                    os.remove(clip_path)
    
    cap.release()
    print(f"Total clips created: {clips_created}")
    return metadata

def save_metadata(metadata):
    """Save clip metadata"""
    metadata_file = os.path.join(OUT_DIR, "clips_metadata.json")
    
    summary = {
        'total_clips': len(metadata),
        'created_at': datetime.now().isoformat(),
        'configuration': {
            'clip_duration': CLIP_DURATION,
            'min_confidence': MIN_CONFIDENCE,
            'target_size': TARGET_CROP_SIZE,
            'min_track_frames': MIN_TRACK_FRAMES
        },
        'clips': metadata
    }
    
    with open(metadata_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"Metadata saved: {metadata_file}")

def main():
    """Main processing function"""
    print("STATIONARY CAMERA PERSON TRACKER")
    print("=" * 50)
    
    # Create output directory
    os.makedirs(OUT_DIR, exist_ok=True)
    
    try:
        # Verify video
        fps, total_frames, width, height = verify_video_robust(VIDEO_PATH)
        
        print(f"Video properties:")
        print(f"  Size: {width}x{height}")
        print(f"  FPS: {fps}")
        print(f"  Frames: {total_frames}")
        print(f"  Duration: {total_frames/fps:.1f}s")
        
        # Process video
        print("Starting clip creation...")
        metadata = create_quality_clips(VIDEO_PATH, fps, total_frames, width, height)
        
        # Save results
        save_metadata(metadata)
        
        print("Processing complete!")
        print(f"Output directory: {OUT_DIR}")
        print(f"Clips created: {len(metadata)}")
        
    except Exception as e:
        logger.error(f"Processing failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()