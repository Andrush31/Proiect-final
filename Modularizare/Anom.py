import os
import cv2
from ultralytics import YOLO


class Anomaly:
    def __init__(self, gui=None):
        self.gui = gui
        self.running = False
        self.cap = None
        self.model = None
        self.recorder = None

    def run_app(self):
        """Main anomaly detection loop with proper start/stop control"""
        self.running = True

        try:
            # Configuration - same as your original
            model_path = 'm_model2.pt'
            min_thresh = 0.30
            cam_index = 0
            imgW, imgH = 1280, 720
            record = False
            nutrition_info = {'gaura furtun neperforata', 'gaura furtun perforata','gaura perfecta', 'gaura dreptunghiulara','gaura cu defect de concetricitate' ,'gaura surub transport'}

            bbox_colors = [(164,120,87), (68,148,228), (93,97,209), (178,182,133), (88,159,106), (96,202,231)]

            # Initialize resources
            if not os.path.exists(model_path):
                print('WARNING: Model path is invalid or model was not found.')
                return

            self.model = YOLO(model_path, task='detect')
            labels = self.model.names
            self.cap = cv2.VideoCapture(0)
            self.cap.set(3, imgW)
            self.cap.set(4, imgH)

            if record:
                record_name = 'demo1.avi'
                record_fps = 30
                self.recorder = cv2.VideoWriter(record_name,
                                                cv2.VideoWriter_fourcc(*'MJPG'),
                                                record_fps,
                                                (imgW, imgH))

            # Main processing loop - now with stop condition
            while self.running:
                ret, frame = self.cap.read()
                if (frame is None) or (not ret):
                    print('Camera error')
                    break

                # Process frame
                results = self.model.track(frame, verbose=False)
                detections = results[0].boxes
                defects_detected = []

                for i in range(len(detections)):
                    xyxy_tensor = detections[i].xyxy.cpu()
                    xyxy = xyxy_tensor.numpy().squeeze()
                    xmin, ymin, xmax, ymax = xyxy.astype(int)
                    classidx = int(detections[i].cls.item())
                    classname = labels[classidx]
                    conf = detections[i].conf.item()

                    if conf > min_thresh:
                        color = bbox_colors[classidx % len(bbox_colors)]
                        cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, 2)

                        label = f'{classname}: {int(conf * 100)}%'
                        labelSize, baseLine = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                        label_ymin = max(ymin, labelSize[1] + 10)

                        cv2.rectangle(frame, (xmin, label_ymin - labelSize[1] - 10),
                                      (xmin + labelSize[0], label_ymin + baseLine - 10),
                                      color, cv2.FILLED)
                        cv2.putText(frame, label, (xmin, label_ymin - 7),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

                        defects_detected.append(classname)

                # Display results
                cv2.rectangle(frame, (10, 10), (450, 130), (50, 50, 50), cv2.FILLED)
                cv2.putText(frame, f'Defects detected: {len(defects_detected)}',
                            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 102, 51), 2)

                cv2.imshow('Defects Detection', frame)
                if record:
                    self.recorder.write(frame)

                # Check for stop conditions - safer window check
                key = cv2.waitKey(5)
                if key in [ord('q'), ord('Q')]:
                    break

                try:
                    # Safely check if window was closed
                    if cv2.getWindowProperty('Defects Detection', cv2.WND_PROP_VISIBLE) < 1:
                        break
                except:
                    # Window was closed/destroyed
                    break

        except Exception as e:
            print(f"Error in detection: {e}")
        finally:
            self.cleanup()

    def stop(self):
        """Signal the detection to stop (DO NOT CLEANUP HERE)"""
        self.running = False  # Let main loop handle cleanup

    def cleanup(self):
        """Release all resources"""
        if self.cap is not None:
            self.cap.release()
        if self.recorder is not None:
            self.recorder.release()
        cv2.destroyAllWindows()
        self.cap = None
        self.model = None
        self.recorder = None


if __name__ == "__main__":
    # Standalone test mode
    detector = Anomaly()
    detector.run_app()