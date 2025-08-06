import cv2
import numpy as np
from collections import deque, Counter
from ultralytics import YOLO
import time


class StabilizedShoeDetector:
    def __init__(self, model_path):
        self.model = YOLO(model_path, task='detect')
        self.labels = self.model.names

        self.history_length = 20
        self.confidence_boost = 0.20
        self.min_consecutive = 8
        self.min_confidence = 0.45
        self.stability_ratio_threshold = 0.75

        self.detection_history = {}
        self.frame_count = 0

        self.protective_keywords = ['protective', 'safety', 'steel toe', 'work boot', 'safety boot']
        self.normal_keywords = ['normal', 'regular', 'casual', 'sneaker', 'shoe', 'trainer']

    def update_detection_history(self, detections):
        current_detections = {}

        if detections is None:
            self.cleanup_old_tracks(set())
            return

        for detection in detections:
            if hasattr(detection, 'id') and detection.id is not None:
                track_id = int(detection.id.item())
                classname = self.labels[int(detection.cls.item())]
                confidence = detection.conf.item()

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

                self.calculate_stability(track_id)
                current_detections[track_id] = detection

        self.cleanup_old_tracks(current_detections.keys())

    def calculate_stability(self, track_id):
        history = self.detection_history[track_id]

        if len(history['class_history']) < 5:
            return

        class_counts = Counter(history['class_history'])
        most_common_class, most_common_count = class_counts.most_common(1)[0]

        recent_classes = list(history['class_history'])[-self.min_consecutive:]
        consecutive_same = all(c == most_common_class for c in recent_classes) if len(recent_classes) >= self.min_consecutive else False

        relevant_confidences = [conf for conf, cls in zip(history['conf_history'], history['class_history']) if cls == most_common_class]

        if relevant_confidences:
            avg_confidence = np.mean(relevant_confidences)
            recent_confidences = relevant_confidences[-5:]
            weighted_confidence = (np.mean(recent_confidences) * 0.7 + avg_confidence * 0.3) if len(recent_confidences) >= 3 else avg_confidence
        else:
            weighted_confidence = 0

        class_ratio = most_common_count / len(history['class_history'])

        if len(relevant_confidences) >= 5:
            recent_conf_trend = np.mean(relevant_confidences[-3:]) - np.mean(relevant_confidences[:3])
            confidence_stable = recent_conf_trend > -0.1
        else:
            confidence_stable = True

        is_stable = (consecutive_same and most_common_count >= self.min_consecutive and class_ratio >= self.stability_ratio_threshold and confidence_stable and weighted_confidence >= self.min_confidence)

        if is_stable:
            history['stable_class'] = most_common_class
            history['stable_confidence'] = min(0.92, weighted_confidence + self.confidence_boost)
            history['consecutive_count'] = len([c for c in recent_classes if c == most_common_class])
        elif history['stable_class'] is not None:
            recent_different = sum(1 for c in recent_classes if c != history['stable_class'])
            if recent_different > len(recent_classes) * 0.4:
                history['stable_class'] = None
                history['stable_confidence'] = 0
                history['consecutive_count'] = 0

    def cleanup_old_tracks(self, current_track_ids):
        max_frames_without_detection = 30
        to_remove = [tid for tid in self.detection_history if tid not in current_track_ids and (self.frame_count - self.detection_history[tid].get('first_seen_frame', self.frame_count)) > max_frames_without_detection]

        for track_id in to_remove:
            del self.detection_history[track_id]

    def get_stable_detections(self, raw_detections):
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

                    if (history['stable_class'] is not None and history['consecutive_count'] >= self.min_consecutive and history['stable_confidence'] >= self.min_confidence):
                        final_class = history['stable_class']
                        final_conf = history['stable_confidence']
                        is_stable = True
                        stability_level = min(1.0, history['consecutive_count'] / self.min_consecutive)
                    else:
                        final_class = current_class
                        final_conf = current_conf
                        is_stable = False
                        stability_level = 0

                    stable_detections.append({
                        'bbox': detection.xyxy.cpu().numpy().squeeze().astype(int),
                        'class': final_class,
                        'conf': final_conf,
                        'track_id': track_id,
                        'is_stable': is_stable,
                        'stability_level': stability_level
                    })

        return stable_detections

    def classify_shoe_type(self, classname):
        classname_lower = classname.lower()
        if any(keyword in classname_lower for keyword in self.protective_keywords):
            return 'protective'
        if any(keyword in classname_lower for keyword in self.normal_keywords):
            return 'normal'
        return 'unknown'

    def get_detection_color(self, classname):
        shoe_type = self.classify_shoe_type(classname)
        return (0, 255, 0) if shoe_type == 'protective' else (0, 0, 255) if shoe_type == 'normal' else (0, 165, 255)

    def get_detection_statistics(self, stable_detections):
        stats = {'total': len(stable_detections), 'protective': 0, 'normal': 0, 'unknown': 0, 'stable': 0, 'unstable': 0}
        for det in stable_detections:
            stats[self.classify_shoe_type(det['class'])] += 1
            stats['stable' if det['is_stable'] else 'unstable'] += 1
        return stats


def main():
    model_path = 'model4.pt'
    min_thresh = 0.5
    cam_index = 0
    imgW, imgH = 1280, 720

    detector = StabilizedShoeDetector(model_path)
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        print(f"Error: Could not open camera {cam_index}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, imgW)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, imgH)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    frame_count = 0
    fps_counter = deque(maxlen=30)
    prev_time = time.time()

    print("Starting shoe detection. Controls:")
    print("  'q' or 'Q' - Quit")
    print("  'r' or 'R' - Reset tracking history")
    print("  '+' or '=' - Increase threshold")
    print("  '-' or '_' - Decrease threshold")
    print("  'p' or 'P' - Save screenshot")

    while True:
        ret, frame = cap.read()
        if not ret:
            print('Unable to read frames from camera')
            break

        frame_count += 1
        detector.frame_count = frame_count

        current_time = time.time()
        fps = 1 / (current_time - prev_time) if (current_time - prev_time) > 0 else 0
        fps_counter.append(fps)
        avg_fps = np.mean(fps_counter)
        prev_time = current_time

        results = detector.model.track(frame, verbose=False, conf=min_thresh, iou=0.5, max_det=10, persist=True)

        if results[0].boxes is not None:
            detector.update_detection_history(results[0].boxes)

        stable_detections = detector.get_stable_detections(results[0].boxes)
        stats = detector.get_detection_statistics(stable_detections)

        for det in stable_detections:
            xmin, ymin, xmax, ymax = det['bbox']
            classname, confidence = det['class'], det['conf']
            track_id, is_stable, stability_level = det['track_id'], det['is_stable'], det.get('stability_level', 0)

            color = detector.get_detection_color(classname)
            if is_stable:
                intensity = 0.7 + (stability_level * 0.3)
                color = tuple(min(255, int(c * intensity)) for c in color)

            thickness = max(2, int(3 + stability_level * 2)) if is_stable else 1
            cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, thickness)
            label = f"ID:{track_id} {classname} {confidence:.2f}"
            if is_stable:
                label += f" (S:{stability_level:.1f})"
            cv2.putText(frame, label, (xmin, ymin - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        overlay_y = 30
        cv2.putText(frame, f"FPS: {avg_fps:.1f}", (10, overlay_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        overlay_y += 30
        cv2.putText(frame, f"Threshold: {min_thresh:.2f}", (10, overlay_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        overlay_y += 30
        cv2.putText(frame, f"Total: {stats['total']}", (10, overlay_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        overlay_y += 25
        cv2.putText(frame, f"Protective: {stats['protective']}", (10, overlay_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        overlay_y += 25
        cv2.putText(frame, f"Normal: {stats['normal']}", (10, overlay_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        overlay_y += 25
        cv2.putText(frame, f"Unknown: {stats['unknown']}", (10, overlay_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
        overlay_y += 25
        cv2.putText(frame, f"Stable: {stats['stable']}, Unstable: {stats['unstable']}", (10, overlay_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow('Stabilized Safety Shoe Detection', frame)
        key = cv2.waitKey(1) & 0xFF

        if key in [ord('q'), ord('Q')]:
            break
        elif key in [ord('r'), ord('R')]:
            detector.detection_history.clear()
            print("Tracking history reset")
        elif key in [ord('+'), ord('=')]:
            min_thresh = min(0.95, min_thresh + 0.05)
            print(f'Threshold increased to: {min_thresh:.2f}')
        elif key in [ord('-'), ord('_')]:
            min_thresh = max(0.10, min_thresh - 0.05)
            print(f'Threshold decreased to: {min_thresh:.2f}')
        elif key in [ord('p'), ord('P')]:
            filename = f'stable_detection_{int(time.time())}_frame_{frame_count}.png'
            cv2.imwrite(filename, frame)
            print(f'Screenshot saved: {filename}')

    cap.release()
    cv2.destroyAllWindows()
    print("Detection stopped and resources cleaned up.")


if __name__ == "__main__":
    main()
