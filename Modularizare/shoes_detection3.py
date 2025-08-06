import cv2
import numpy as np
from collections import deque, Counter
from ultralytics import YOLO
import time
import csv
import os
from datetime import datetime, date
import pandas as pd


class StabilizedShoeDetector:
    def __init__(self, model_path, csv_file_path='shoe_detection_log.csv'):
        """
        Initialize the stabilized shoe detector with improved tracking and stability.

        Args:
            model_path (str): Path to the YOLO model file
            csv_file_path (str): Path to the CSV file for logging detections
        """
        self.model = YOLO(model_path, task='detect')
        self.labels = self.model.names
        self.csv_file_path = csv_file_path

        # Optimized temporal filtering parameters
        self.history_length = 12  # Further reduced for better performance
        self.confidence_boost = 0.12  # Reduced for smoother operation
        self.min_consecutive = 5  # Reduced for faster detection
        self.min_confidence = 0.45
        self.stability_ratio_threshold = 0.65  # Reduced for faster stability

        # Tracking state
        self.detection_history = {}
        self.frame_count = 0

        # Classification keywords for shoe types
        self.protective_keywords = ['protective', 'safety', 'steel toe', 'work boot', 'safety boot']
        self.normal_keywords = ['normal', 'regular', 'casual', 'sneaker', 'shoe', 'trainer']

        # CSV logging variables
        self.daily_counts = {'protective': 0, 'normal': 0}
        self.current_date = date.today()

        # Advanced duplicate prevention system
        self.min_redetection_interval = 300  # 5 minutes in seconds
        self.track_position_history = {}
        self.significant_movement_threshold = 80
        
        # Spatial clustering for duplicate detection
        self.spatial_clusters = {}
        self.cluster_radius = 150
        self.cluster_timeout = 600

        # Initialize CSV file
        self.initialize_csv()
        self.load_daily_counts()

    def initialize_csv(self):
        """Initialize the CSV file with headers if it doesn't exist."""
        if not os.path.exists(self.csv_file_path):
            with open(self.csv_file_path, 'w', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow([
                    'Date', 'Time', 'Track_ID', 'Shoe_Type', 'Confidence', 
                    'Stability_Level', 'Daily_Protective_Count', 'Daily_Normal_Count'
                ])
            print(f"Created new CSV file: {self.csv_file_path}")
        else:
            print(f"Using existing CSV file: {self.csv_file_path}")

    def load_daily_counts(self):
        """Load daily counts from the CSV file for today's date."""
        today = date.today().strftime('%Y-%m-%d')

        if os.path.exists(self.csv_file_path):
            try:
                df = pd.read_csv(self.csv_file_path)
                if not df.empty:
                    today_records = df[df['Date'] == today]
                    if not today_records.empty:
                        latest_record = today_records.iloc[-1]
                        self.daily_counts['protective'] = int(latest_record['Daily_Protective_Count'])
                        self.daily_counts['normal'] = int(latest_record['Daily_Normal_Count'])
                        print(f"Loaded daily counts - Protective: {self.daily_counts['protective']}, Normal: {self.daily_counts['normal']}")
                    else:
                        print("No records found for today. Starting with zero counts.")
            except Exception as e:
                print(f"Error loading daily counts: {e}")
                print("Starting with zero counts.")

    def check_date_change(self):
        """Check if the date has changed and reset daily counts if needed."""
        today = date.today()
        if today != self.current_date:
            print(f"Date changed from {self.current_date} to {today}. Resetting daily counts.")
            self.current_date = today
            self.daily_counts = {'protective': 0, 'normal': 0}
            self.track_position_history.clear()
            self.spatial_clusters.clear()

    def calculate_bbox_center(self, bbox):
        """Calculate the center point of a bounding box."""
        xmin, ymin, xmax, ymax = bbox
        return (xmin + xmax) // 2, (ymin + ymax) // 2

    def find_spatial_cluster(self, position, shoe_type, current_time):
        """Find if a detection belongs to an existing spatial cluster."""
        for cluster_id, cluster_data in self.spatial_clusters.items():
            if cluster_data['shoe_type'] != shoe_type:
                continue
                
            cluster_center = cluster_data['center']
            distance = np.sqrt((position[0] - cluster_center[0]) ** 2 + (position[1] - cluster_center[1]) ** 2)
            
            if distance <= self.cluster_radius and current_time - cluster_data['last_seen'] <= self.cluster_timeout:
                return cluster_id
        return None

    def update_spatial_cluster(self, cluster_id, position, current_time):
        """Update an existing spatial cluster with new detection."""
        cluster = self.spatial_clusters[cluster_id]
        old_center = cluster['center']
        cluster['center'] = (int(0.7 * old_center[0] + 0.3 * position[0]), int(0.7 * old_center[1] + 0.3 * position[1]))
        cluster['last_seen'] = current_time
        cluster['detection_count'] += 1

    def create_spatial_cluster(self, position, shoe_type, track_id, current_time):
        """Create a new spatial cluster for a detection."""
        cluster_id = f"cluster_{len(self.spatial_clusters)}_{shoe_type}_{current_time}"
        self.spatial_clusters[cluster_id] = {
            'center': position,
            'shoe_type': shoe_type,
            'track_id': track_id,
            'first_seen': current_time,
            'last_seen': current_time,
            'detection_count': 1
        }
        return cluster_id

    def cleanup_old_clusters(self, current_time):
        """Remove old spatial clusters that are no longer relevant."""
        to_remove = [cluster_id for cluster_id, cluster_data in self.spatial_clusters.items() 
                    if current_time - cluster_data['last_seen'] > self.cluster_timeout]
        for cluster_id in to_remove:
            del self.spatial_clusters[cluster_id]

    def should_log_detection(self, track_id, shoe_type, current_center):
        """Advanced duplicate detection using spatial clustering and temporal analysis."""
        current_time = time.time()
        self.cleanup_old_clusters(current_time)
        
        existing_cluster_id = self.find_spatial_cluster(current_center, shoe_type, current_time)
        
        if existing_cluster_id:
            cluster_data = self.spatial_clusters[existing_cluster_id]
            time_since_last_log = current_time - cluster_data['last_seen']
            
            if time_since_last_log >= self.min_redetection_interval:
                self.update_spatial_cluster(existing_cluster_id, current_center, current_time)
                print(f"Re-detecting {shoe_type} shoe in existing cluster after {time_since_last_log:.1f}s")
                return True, existing_cluster_id
            else:
                self.update_spatial_cluster(existing_cluster_id, current_center, current_time)
                return False, existing_cluster_id
        else:
            new_cluster_id = self.create_spatial_cluster(current_center, shoe_type, track_id, current_time)
            print(f"New {shoe_type} shoe detection - creating spatial cluster")
            return True, new_cluster_id

    def log_detection_to_csv(self, detection_data):
        """Log a detection to the CSV file."""
        try:
            with open(self.csv_file_path, 'a', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow([
                    detection_data['date'], detection_data['time'], detection_data['track_id'],
                    detection_data['shoe_type'], detection_data['confidence'],
                    detection_data['stability_level'], self.daily_counts['protective'], self.daily_counts['normal']
                ])
        except Exception as e:
            print(f"Error writing to CSV: {e}")

    def update_detection_history(self, detections):
        """Update the detection history for all tracked objects."""
        self.check_date_change()
        current_detections = {}

        if detections is None:
            self.cleanup_old_tracks(set())
            return

        for detection in detections:
            if hasattr(detection, 'id') and detection.id is not None:
                track_id = int(detection.id.item())
                classname = self.labels[int(detection.cls.item())]
                confidence = detection.conf.item()
                bbox = detection.xyxy.cpu().numpy().squeeze().astype(int)
                current_center = self.calculate_bbox_center(bbox)

                if track_id not in self.track_position_history:
                    self.track_position_history[track_id] = {'last_center': current_center, 'first_seen': time.time()}
                else:
                    self.track_position_history[track_id]['last_center'] = current_center

                if confidence < self.min_confidence:
                    continue

                if track_id not in self.detection_history:
                    self.detection_history[track_id] = {
                        'class_history': deque(maxlen=self.history_length),
                        'conf_history': deque(maxlen=self.history_length),
                        'stable_class': None,
                        'stable_confidence': 0,
                        'consecutive_count': 0,
                        'last_class': None,
                        'first_seen_frame': self.frame_count
                    }

                history = self.detection_history[track_id]
                history['class_history'].append(classname)
                history['conf_history'].append(confidence)
                history['last_class'] = classname

                self.calculate_stability(track_id, current_center)
                current_detections[track_id] = detection

        self.cleanup_old_tracks(current_detections.keys())

    def calculate_stability(self, track_id, current_center):
        """Calculate the stability of a tracked object's classification."""
        history = self.detection_history[track_id]

        if len(history['class_history']) < 5:
            return

        class_counts = Counter(history['class_history'])
        most_common_class, most_common_count = class_counts.most_common(1)[0]

        recent_classes = list(history['class_history'])[-self.min_consecutive:]
        consecutive_same = len(recent_classes) >= self.min_consecutive and all(c == most_common_class for c in recent_classes)

        relevant_confidences = [conf for conf, cls in zip(history['conf_history'], history['class_history']) if cls == most_common_class]

        if relevant_confidences:
            avg_confidence = np.mean(relevant_confidences)
            recent_confidences = relevant_confidences[-5:]
            weighted_confidence = np.mean(recent_confidences) * 0.7 + avg_confidence * 0.3 if len(recent_confidences) >= 3 else avg_confidence
        else:
            weighted_confidence = 0

        class_ratio = most_common_count / len(history['class_history'])

        if len(relevant_confidences) >= 5:
            recent_conf_trend = np.mean(recent_confidences[-3:]) - np.mean(relevant_confidences[:3])
            confidence_stable = recent_conf_trend > -0.1
        else:
            confidence_stable = True

        is_stable = (consecutive_same and most_common_count >= self.min_consecutive and 
                     class_ratio >= self.stability_ratio_threshold and confidence_stable and 
                     weighted_confidence >= self.min_confidence)

        if is_stable:
            history['stable_class'] = most_common_class
            boosted_conf = min(0.92, weighted_confidence + self.confidence_boost)
            history['stable_confidence'] = boosted_conf
            history['consecutive_count'] = len([c for c in recent_classes if c == most_common_class])

            shoe_type = self.classify_shoe_type(most_common_class)

            if shoe_type in ['protective', 'normal']:
                should_log, cluster_id = self.should_log_detection(track_id, shoe_type, current_center)
                
                if should_log:
                    self.daily_counts[shoe_type] += 1

                    now = datetime.now()
                    detection_data = {
                        'date': self.current_date.strftime('%Y-%m-%d'),
                        'time': now.strftime('%H:%M:%S'),
                        'track_id': track_id,
                        'shoe_type': shoe_type,
                        'confidence': round(boosted_conf, 3),
                        'stability_level': round(history['consecutive_count'] / self.min_consecutive, 2)
                    }

                    self.log_detection_to_csv(detection_data)
                    print(f"Logged {shoe_type} shoe detection - ID: {track_id}, Cluster: {cluster_id}")

        elif history['stable_class'] is not None:
            recent_different = sum(1 for c in recent_classes if c != history['stable_class'])
            if recent_different > len(recent_classes) * 0.4:
                history['stable_class'] = None
                history['stable_confidence'] = 0
                history['consecutive_count'] = 0

    def cleanup_old_tracks(self, current_track_ids):
        """Remove tracking history for objects that haven't been seen recently."""
        max_frames_without_detection = 30
        to_remove = []

        for tid in self.detection_history:
            if tid not in current_track_ids:
                history = self.detection_history[tid]
                frames_since_first_seen = self.frame_count - history.get('first_seen_frame', self.frame_count)
                if frames_since_first_seen > max_frames_without_detection:
                    to_remove.append(tid)

        for track_id in to_remove:
            del self.detection_history[track_id]
            if track_id in self.track_position_history:
                del self.track_position_history[track_id]

    def get_stable_detections(self, raw_detections):
        """Get filtered detections with stability information."""
        stable_detections = []

        if raw_detections is None:
            return stable_detections

        for detection in raw_detections:
            if hasattr(detection, 'id') and detection.id is not None:
                track_id = int(detection.id.item())

                if track_id in self.detection_history:
                    history = self.detection_history[track_id]
                    current_class = self.labels[int(detection.cls.item())]
                    current_conf = detection.conf.item()

                    if current_conf < self.min_confidence:
                        continue

                    if (history['stable_class'] is not None and history['consecutive_count'] >= self.min_consecutive and 
                        history['stable_confidence'] >= self.min_confidence):

                        final_class = history['stable_class']
                        final_conf = history['stable_confidence']
                        is_stable = True
                        stability_level = min(1.0, history['consecutive_count'] / self.min_consecutive)
                    else:
                        final_class = current_class
                        final_conf = current_conf
                        is_stable = False
                        stability_level = 0

                    stable_detection = {
                        'bbox': detection.xyxy.cpu().numpy().squeeze().astype(int),
                        'class': final_class,
                        'conf': final_conf,
                        'track_id': track_id,
                        'is_stable': is_stable,
                        'stability_level': stability_level
                    }
                    stable_detections.append(stable_detection)

        return stable_detections

    def classify_shoe_type(self, classname):
        """Classify shoe type based on class name with flexible matching."""
        classname_lower = classname.lower()

        for keyword in self.protective_keywords:
            if keyword in classname_lower:
                return 'protective'

        for keyword in self.normal_keywords:
            if keyword in classname_lower:
                return 'normal'

        return 'unknown'

    def get_detection_color(self, classname):
        """Get the appropriate color for a detection class."""
        shoe_type = self.classify_shoe_type(classname)

        if shoe_type == 'protective':
            return (0, 255, 0)  # Green for protective shoes
        elif shoe_type == 'normal':
            return (0, 0, 255)  # Red for normal shoes
        else:
            return (0, 165, 255)  # Orange for unknown/other classes

    def get_daily_summary(self):
        """Get daily summary statistics."""
        return {
            'date': self.current_date.strftime('%Y-%m-%d'),
            'protective_count': self.daily_counts['protective'],
            'normal_count': self.daily_counts['normal'],
            'total_count': self.daily_counts['protective'] + self.daily_counts['normal']
        }


def main():
    """Main function for standalone testing of the shoe detector."""
    model_path = 'model4.pt'
    csv_file_path = 'shoe_detection_log.csv'
    min_thresh = 0.5
    cam_index = 0
    imgW, imgH = 1280, 720

    detector = StabilizedShoeDetector(model_path, csv_file_path)

    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        print(f"Error: Could not open camera {cam_index}")
        return

    # Optimized camera settings for smoother performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, imgW)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, imgH)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)  # Disable autofocus for better performance
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # Manual exposure for consistency

    frame_count = 0
    fps_counter = deque(maxlen=30)
    prev_time = time.time()

    print("Starting optimized shoe detection with intelligent duplicate prevention. Controls:")
    print("  'q' or 'Q' - Quit")
    print("  'r' or 'R' - Reset tracking history")
    print("  '+' or '=' - Increase threshold")
    print("  '-' or '_' - Decrease threshold")
    print("  'p' or 'P' - Save screenshot")
    print("  's' or 'S' - Show daily summary")
    print(f"  CSV file: {csv_file_path}")

    while True:
        ret, frame = cap.read()
        if not ret:
            print('Unable to read frames from camera')
            break

        frame_count += 1
        detector.frame_count = frame_count

        # Calculate FPS
        current_time = time.time()
        fps = 1 / (current_time - prev_time) if (current_time - prev_time) > 0 else 0
        fps_counter.append(fps)
        avg_fps = np.mean(fps_counter)
        prev_time = current_time

        # Run detection with tracking
        results = detector.model.track(
            frame,
            verbose=False,
            conf=min_thresh,
            iou=0.5,
            max_det=10,
            persist=True
        )

        # Update detection history
        if results[0].boxes is not None:
            detector.update_detection_history(results[0].boxes)

        # Get stable detections for display
        stable_detections = detector.get_stable_detections(results[0].boxes)

        # Draw detection boxes
        for det in stable_detections:
            xmin, ymin, xmax, ymax = det['bbox']
            classname = det['class']
            is_stable = det['is_stable']

            color = detector.get_detection_color(classname)
            thickness = 3 if is_stable else 1
            cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, thickness)

        # Display frame
        cv2.imshow('Safety Shoe Detection (Optimized)', frame)

        # Handle key presses
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q') or key == ord('Q'):
            break
        elif key == ord('r') or key == ord('R'):
            detector.detection_history.clear()
            detector.track_position_history.clear()
            detector.spatial_clusters.clear()
            print("Tracking history and clusters reset")
        elif key == ord('+') or key == ord('='):
            min_thresh = min(0.95, min_thresh + 0.05)
            print(f'Threshold increased to: {min_thresh:.2f}')
        elif key == ord('-') or key == ord('_'):
            min_thresh = max(0.10, min_thresh - 0.05)
            print(f'Threshold decreased to: {min_thresh:.2f}')
        elif key == ord('p') or key == ord('P'):
            timestamp = int(time.time())
            filename = f'detection_{timestamp}_frame_{frame_count}.png'
            cv2.imwrite(filename, frame)
            print(f'Screenshot saved: {filename}')
        elif key == ord('s') or key == ord('S'):
            summary = detector.get_daily_summary()
            print(f"\nDaily Summary for {summary['date']}:")
            print(f"  Protective shoes detected: {summary['protective_count']}")
            print(f"  Normal shoes detected: {summary['normal_count']}")
            print(f"  Total shoes detected: {summary['total_count']}")
            print(f"  Active clusters: {len(detector.spatial_clusters)}")
            print(f"  CSV file: {csv_file_path}")

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

    # Final summary
    final_summary = detector.get_daily_summary()
    print("\n" + "=" * 50)
    print("FINAL DAILY SUMMARY")
    print("=" * 50)
    print(f"Date: {final_summary['date']}")
    print(f"Protective shoes detected: {final_summary['protective_count']}")
    print(f"Normal shoes detected: {final_summary['normal_count']}")
    print(f"Total shoes detected: {final_summary['total_count']}")
    print(f"Data saved to: {csv_file_path}")
    print("Detection stopped and resources cleaned up.")


if __name__ == "__main__":
    main()