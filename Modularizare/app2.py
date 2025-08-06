import argparse
import copy
import csv
import itertools
import time
import threading
from collections import Counter, deque

import cv2 as cv
import mediapipe as mp
import numpy as np

from model import KeyPointClassifier, PointHistoryClassifier
from utils import CvFpsCalc


class HandGestureRecognition:
    def __init__(self, gui_instance=None):
        self.gui = gui_instance
        self.is_running = False
        self.cap = None
        self.thread = None
        self.stop_event = threading.Event()
        
        # Initialize parameters
        self.cap_device = 0
        self.cap_width = 1280  # Higher resolution for better quality
        self.cap_height = 720  # Higher resolution for better quality
        self.use_static_image_mode = False
        self.min_detection_confidence = 0.7
        self.min_tracking_confidence = 0.5
        self.use_brect = True
        
        # Camera optimization parameters
        self.cap_fps = 30  # Target FPS
        self.cap_buffer_size = 1  # Minimize buffer for lower latency
        
        # Initialize models
        self.mp_hands = mp.solutions.hands
        self.hands = None
        self.keypoint_classifier = None
        self.point_history_classifier = None
        
        # Labels
        self.keypoint_classifier_labels = []
        self.point_history_classifier_labels = []
        
        # FPS and history
        self.cvFpsCalc = None
        self.history_length = 16
        self.point_history = deque(maxlen=self.history_length)
        self.finger_gesture_history = deque(maxlen=self.history_length)
        
        # Authorization variables
        self.authorized = False
        self.auth_start_time = None
        self.auth_duration = 2.0
        self.ok_sign_confirmed = False
        self.last_ok_detection = 0
        self.ok_confirmation_duration = 1.5
        
        # Timer variables for OK sign recognition
        self.recognition_start_time = None
        self.recognition_timeout = 30.0  # 30 seconds
        self.recognition_timed_out = False
        self.warning_shown = False
        
        # Mode variables
        self.mode = 0
        self.number = -1
        
        # Initialize models
        self.initialize_models()
    
    def initialize_models(self):
        """Initialize all models and load labels"""
        try:
            # Initialize MediaPipe Hands
            self.hands = self.mp_hands.Hands(
                static_image_mode=self.use_static_image_mode,
                max_num_hands=2,
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
            
            # Initialize classifiers
            self.keypoint_classifier = KeyPointClassifier()
            self.point_history_classifier = PointHistoryClassifier()
            
            # Load labels
            with open('model/keypoint_classifier/keypoint_classifier_label.csv',
                      encoding='utf-8-sig') as f:
                keypoint_classifier_labels = csv.reader(f)
                self.keypoint_classifier_labels = [row[0] for row in keypoint_classifier_labels]
                
            with open('model/point_history_classifier/point_history_classifier_label.csv',
                      encoding='utf-8-sig') as f:
                point_history_classifier_labels = csv.reader(f)
                self.point_history_classifier_labels = [row[0] for row in point_history_classifier_labels]
            
            # Initialize FPS calculator
            self.cvFpsCalc = CvFpsCalc(buffer_len=10)
            
            if self.gui:
                self.gui.log_message("Hand gesture recognition models initialized successfully")
                
        except Exception as e:
            if self.gui:
                self.gui.log_message(f"Error initializing hand gesture models: {str(e)}", "Error")
            raise e
    
    def start_recognition(self):
        """Start hand gesture recognition"""
        if self.is_running:
            if self.gui:
                self.gui.log_message("Hand gesture recognition is already running")
            return
        
        try:
            self.is_running = True
            self.stop_event.clear()
            
            # Reset timer variables
            self.recognition_start_time = time.time()
            self.recognition_timed_out = False
            self.warning_shown = False
            self.authorized = False
            self.ok_sign_confirmed = False
            self.last_ok_detection = 0
            
            # Initialize camera with optimizations
            self.cap = cv.VideoCapture(self.cap_device)
            self.cap.set(cv.CAP_PROP_FRAME_WIDTH, self.cap_width)
            self.cap.set(cv.CAP_PROP_FRAME_HEIGHT, self.cap_height)
            self.cap.set(cv.CAP_PROP_FPS, self.cap_fps)
            self.cap.set(cv.CAP_PROP_BUFFERSIZE, self.cap_buffer_size)
            # Additional optimizations for better performance
            self.cap.set(cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*'MJPG'))
            self.cap.set(cv.CAP_PROP_AUTOFOCUS, 0)  # Disable autofocus for faster processing
            
            if not self.cap.isOpened():
                raise Exception("Could not open camera")
            
            # Start recognition thread
            self.thread = threading.Thread(target=self.recognition_loop, daemon=True)
            self.thread.start()
            
            if self.gui:
                self.gui.log_message("Hand gesture recognition started - 30 seconds to detect OK sign")
                self.gui.update_status("Hand gesture recognition running", "green")
                
        except Exception as e:
            self.is_running = False
            if self.gui:
                self.gui.log_message(f"Error starting hand gesture recognition: {str(e)}", "Error")
                self.gui.update_status(f"Error: {str(e)}", "red")
    
    def stop_recognition(self):
        """Stop hand gesture recognition"""
        if not self.is_running:
            if self.gui:
                self.gui.log_message("Hand gesture recognition is not running")
            return
        
        try:
            self.is_running = False
            self.stop_event.set()
            
            # Wait for thread to finish
            if self.thread and self.thread.is_alive():
                self.thread.join(timeout=2.0)
            
            # Release camera
            if self.cap:
                self.cap.release()
                self.cap = None
            
            # Close windows
            cv.destroyAllWindows()
            
            if self.gui:
                self.gui.log_message("Hand gesture recognition stopped")
                self.gui.update_status("Hand gesture recognition stopped", "orange")
                
        except Exception as e:
            if self.gui:
                self.gui.log_message(f"Error stopping hand gesture recognition: {str(e)}", "Error")
    
    def recognition_loop(self):
        """Main recognition loop"""
        window_name = 'Hand Gesture Recognition'
        
        try:
            # Create window
            cv.namedWindow(window_name, cv.WINDOW_NORMAL)
            cv.resizeWindow(window_name, 1280, 720)  # Match camera resolution
            
            while self.is_running and not self.stop_event.is_set():
                fps = self.cvFpsCalc.get()
                
                # Check for key presses
                key = cv.waitKey(10)
                if key == 27:  # ESC
                    break
                
                self.number, self.mode = self.select_mode(key, self.mode)
                
                # Check timer
                current_time = time.time()
                elapsed_time = current_time - self.recognition_start_time
                remaining_time = max(0, self.recognition_timeout - elapsed_time)
                
                # Check if time has run out
                if remaining_time <= 0 and not self.recognition_timed_out:
                    self.recognition_timed_out = True
                    if self.gui:
                        self.gui.log_message("Time limit reached - OK sign not detected", "Warning")
                
                # Camera capture
                ret, image = self.cap.read()
                if not ret:
                    break
                
                image = cv.flip(image, 1)  # Mirror display
                debug_image = copy.deepcopy(image)
                
                # Detection implementation
                image = cv.cvtColor(image, cv.COLOR_BGR2RGB)
                image.flags.writeable = False
                results = self.hands.process(image)
                image.flags.writeable = True
                
                current_time = time.time()
                
                # Check if authorization has expired
                if self.authorized and current_time - self.auth_start_time > self.auth_duration:
                    self.authorized = False
                    self.peace_sign_confirmed = False
                
                if results.multi_hand_landmarks is not None:
                    for hand_landmarks, handedness in zip(results.multi_hand_landmarks,
                                                          results.multi_handedness):
                        # Bounding box calculation
                        brect = self.calc_bounding_rect(debug_image, hand_landmarks)
                        # Landmark calculation
                        landmark_list = self.calc_landmark_list(debug_image, hand_landmarks)
                        
                        # Conversion to relative coordinates / normalized coordinates
                        pre_processed_landmark_list = self.pre_process_landmark(landmark_list)
                        pre_processed_point_history_list = self.pre_process_point_history(
                            debug_image, self.point_history)
                        
                        # Write to the dataset file
                        self.logging_csv(self.number, self.mode, pre_processed_landmark_list,
                                        pre_processed_point_history_list)
                        
                        # Hand sign classification
                        hand_sign_id = self.keypoint_classifier(pre_processed_landmark_list)
                        
                        # Strict OK sign detection with confirmation
                        if hand_sign_id == 3:  # OK sign detected
                            if self.last_ok_detection == 0:
                                self.last_ok_detection = current_time
                            elif current_time - self.last_ok_detection >= self.ok_confirmation_duration:
                                if not self.ok_sign_confirmed:
                                    self.ok_sign_confirmed = True
                                    if not self.authorized:
                                        self.authorized = True
                                        self.auth_start_time = current_time
                                        if self.gui:
                                            self.gui.log_message("OK sign detected! Authorization successful")
                                        # Stop recognition after successful detection
                                        self.is_running = False
                                        break
                        else:
                            # Reset OK sign detection if any other gesture is detected
                            self.last_ok_detection = 0
                            self.ok_sign_confirmed = False
                        
                        if hand_sign_id == 3:  # OK gesture
                            self.point_history.append(landmark_list[8])
                        else:
                            self.point_history.append([0, 0])
                        
                        # Finger gesture classification
                        finger_gesture_id = 0
                        point_history_len = len(pre_processed_point_history_list)
                        if point_history_len == (self.history_length * 2):
                            finger_gesture_id = self.point_history_classifier(
                                pre_processed_point_history_list)
                        
                        # Calculates the gesture IDs in the latest detection
                        self.finger_gesture_history.append(finger_gesture_id)
                        most_common_fg_id = Counter(self.finger_gesture_history).most_common()
                        
                        # Drawing part
                        debug_image = self.draw_bounding_rect(self.use_brect, debug_image, brect)
                        debug_image = self.draw_landmarks(debug_image, landmark_list, self.authorized)
                        debug_image = self.draw_info_text(
                            debug_image,
                            brect,
                            handedness,
                            self.keypoint_classifier_labels[hand_sign_id],
                            self.point_history_classifier_labels[most_common_fg_id[0][0]],
                        )
                else:
                    # Reset OK sign detection when no hand is detected
                    self.last_ok_detection = 0
                    self.ok_sign_confirmed = False
                    self.point_history.append([0, 0])
                
                debug_image = self.draw_point_history(debug_image, self.point_history)
                debug_image = self.draw_info(debug_image, fps, self.mode, self.number)
                
                # Draw timer and status messages
                debug_image = self.draw_timer_info(debug_image, remaining_time)
                
                # Draw authorization message
                if self.authorized:
                    debug_image = self.draw_authorization_message(debug_image)
                
                # Draw warning if time ran out
                if self.recognition_timed_out:
                    debug_image = self.draw_timeout_warning(debug_image)
                
                # Show frame
                cv.imshow(window_name, debug_image)
                
                # Small delay to prevent excessive CPU usage
                time.sleep(0.01)
                
        except Exception as e:
            if self.gui:
                self.gui.log_message(f"Error in hand gesture recognition loop: {str(e)}", "Error")
        finally:
            # Cleanup
            if self.cap:
                self.cap.release()
            cv.destroyAllWindows()
    
    def select_mode(self, key, mode):
        number = -1
        if 48 <= key <= 57:  # 0 ~ 9
            number = key - 48
        if key == 110:  # n
            mode = 0
        if key == 107:  # k
            mode = 1
        if key == 104:  # h
            mode = 2
        return number, mode
    
    def calc_bounding_rect(self, image, landmarks):
        image_width, image_height = image.shape[1], image.shape[0]
        
        landmark_array = np.empty((0, 2), int)
        
        for _, landmark in enumerate(landmarks.landmark):
            landmark_x = min(int(landmark.x * image_width), image_width - 1)
            landmark_y = min(int(landmark.y * image_height), image_height - 1)
            
            landmark_point = [np.array((landmark_x, landmark_y))]
            landmark_array = np.append(landmark_array, landmark_point, axis=0)
        
        x, y, w, h = cv.boundingRect(landmark_array)
        return [x, y, x + w, y + h]
    
    def calc_landmark_list(self, image, landmarks):
        image_width, image_height = image.shape[1], image.shape[0]
        
        landmark_point = []
        
        # Keypoint
        for _, landmark in enumerate(landmarks.landmark):
            landmark_x = min(int(landmark.x * image_width), image_width - 1)
            landmark_y = min(int(landmark.y * image_height), image_height - 1)
            
            landmark_point.append([landmark_x, landmark_y])
        
        return landmark_point
    
    def pre_process_landmark(self, landmark_list):
        temp_landmark_list = copy.deepcopy(landmark_list)
        
        # Convert to relative coordinates
        base_x, base_y = 0, 0
        for index, landmark_point in enumerate(temp_landmark_list):
            if index == 0:
                base_x, base_y = landmark_point[0], landmark_point[1]
            
            temp_landmark_list[index][0] = temp_landmark_list[index][0] - base_x
            temp_landmark_list[index][1] = temp_landmark_list[index][1] - base_y
        
        # Convert to a one-dimensional list
        temp_landmark_list = list(itertools.chain.from_iterable(temp_landmark_list))
        
        # Normalization
        max_value = max(list(map(abs, temp_landmark_list)))
        
        def normalize_(n):
            return n / max_value
        
        temp_landmark_list = list(map(normalize_, temp_landmark_list))
        
        return temp_landmark_list
    
    def pre_process_point_history(self, image, point_history):
        image_width, image_height = image.shape[1], image.shape[0]
        
        temp_point_history = copy.deepcopy(point_history)
        
        # Convert to relative coordinates
        base_x, base_y = 0, 0
        for index, point in enumerate(temp_point_history):
            if index == 0:
                base_x, base_y = point[0], point[1]
            
            temp_point_history[index][0] = (temp_point_history[index][0] - base_x) / image_width
            temp_point_history[index][1] = (temp_point_history[index][1] - base_y) / image_height
        
        # Convert to a one-dimensional list
        temp_point_history = list(itertools.chain.from_iterable(temp_point_history))
        
        return temp_point_history
    
    def logging_csv(self, number, mode, landmark_list, point_history_list):
        if mode == 0:
            pass
        if mode == 1 and (0 <= number <= 9):
            csv_path = 'model/keypoint_classifier/keypoint.csv'
            with open(csv_path, 'a', newline="") as f:
                writer = csv.writer(f)
                writer.writerow([number, *landmark_list])
        if mode == 2 and (0 <= number <= 9):
            csv_path = 'model/point_history_classifier/point_history.csv'
            with open(csv_path, 'a', newline="") as f:
                writer = csv.writer(f)
                writer.writerow([number, *point_history_list])
    
    def draw_landmarks(self, image, landmark_point, authorized=False):
        # Set colors based on authorization status
        if authorized:
            line_color_main = (0, 255, 0)  # Green when authorized
            line_color_sub = (0, 200, 0)  # Darker green
            point_color_main = (0, 255, 0)
            point_color_sub = (0, 200, 0)
        else:
            line_color_main = (0, 0, 0)  # Original black
            line_color_sub = (255, 255, 255)  # Original white
            point_color_main = (0, 0, 0)
            point_color_sub = (255, 255, 255)
        
        if len(landmark_point) > 0:
            # Thumb
            cv.line(image, tuple(landmark_point[2]), tuple(landmark_point[3]),
                    line_color_main, 6)
            cv.line(image, tuple(landmark_point[2]), tuple(landmark_point[3]),
                    line_color_sub, 2)
            cv.line(image, tuple(landmark_point[3]), tuple(landmark_point[4]),
                    line_color_main, 6)
            cv.line(image, tuple(landmark_point[3]), tuple(landmark_point[4]),
                    line_color_sub, 2)
            
            # Index finger
            cv.line(image, tuple(landmark_point[5]), tuple(landmark_point[6]),
                    line_color_main, 6)
            cv.line(image, tuple(landmark_point[5]), tuple(landmark_point[6]),
                    line_color_sub, 2)
            cv.line(image, tuple(landmark_point[6]), tuple(landmark_point[7]),
                    line_color_main, 6)
            cv.line(image, tuple(landmark_point[6]), tuple(landmark_point[7]),
                    line_color_sub, 2)
            cv.line(image, tuple(landmark_point[7]), tuple(landmark_point[8]),
                    line_color_main, 6)
            cv.line(image, tuple(landmark_point[7]), tuple(landmark_point[8]),
                    line_color_sub, 2)
            
            # Middle finger
            cv.line(image, tuple(landmark_point[9]), tuple(landmark_point[10]),
                    line_color_main, 6)
            cv.line(image, tuple(landmark_point[9]), tuple(landmark_point[10]),
                    line_color_sub, 2)
            cv.line(image, tuple(landmark_point[10]), tuple(landmark_point[11]),
                    line_color_main, 6)
            cv.line(image, tuple(landmark_point[10]), tuple(landmark_point[11]),
                    line_color_sub, 2)
            cv.line(image, tuple(landmark_point[11]), tuple(landmark_point[12]),
                    line_color_main, 6)
            cv.line(image, tuple(landmark_point[11]), tuple(landmark_point[12]),
                    line_color_sub, 2)
            
            # Ring finger
            cv.line(image, tuple(landmark_point[13]), tuple(landmark_point[14]),
                    line_color_main, 6)
            cv.line(image, tuple(landmark_point[13]), tuple(landmark_point[14]),
                    line_color_sub, 2)
            cv.line(image, tuple(landmark_point[14]), tuple(landmark_point[15]),
                    line_color_main, 6)
            cv.line(image, tuple(landmark_point[14]), tuple(landmark_point[15]),
                    line_color_sub, 2)
            cv.line(image, tuple(landmark_point[15]), tuple(landmark_point[16]),
                    line_color_main, 6)
            cv.line(image, tuple(landmark_point[15]), tuple(landmark_point[16]),
                    line_color_sub, 2)
            
            # Little finger
            cv.line(image, tuple(landmark_point[17]), tuple(landmark_point[18]),
                    line_color_main, 6)
            cv.line(image, tuple(landmark_point[17]), tuple(landmark_point[18]),
                    line_color_sub, 2)
            cv.line(image, tuple(landmark_point[18]), tuple(landmark_point[19]),
                    line_color_main, 6)
            cv.line(image, tuple(landmark_point[18]), tuple(landmark_point[19]),
                    line_color_sub, 2)
            cv.line(image, tuple(landmark_point[19]), tuple(landmark_point[20]),
                    line_color_main, 6)
            cv.line(image, tuple(landmark_point[19]), tuple(landmark_point[20]),
                    line_color_sub, 2)
            
            # Palm
            cv.line(image, tuple(landmark_point[0]), tuple(landmark_point[1]),
                    line_color_main, 6)
            cv.line(image, tuple(landmark_point[0]), tuple(landmark_point[1]),
                    line_color_sub, 2)
            cv.line(image, tuple(landmark_point[1]), tuple(landmark_point[2]),
                    line_color_main, 6)
            cv.line(image, tuple(landmark_point[1]), tuple(landmark_point[2]),
                    line_color_sub, 2)
            cv.line(image, tuple(landmark_point[2]), tuple(landmark_point[5]),
                    line_color_main, 6)
            cv.line(image, tuple(landmark_point[2]), tuple(landmark_point[5]),
                    line_color_sub, 2)
            cv.line(image, tuple(landmark_point[5]), tuple(landmark_point[9]),
                    line_color_main, 6)
            cv.line(image, tuple(landmark_point[5]), tuple(landmark_point[9]),
                    line_color_sub, 2)
            cv.line(image, tuple(landmark_point[9]), tuple(landmark_point[13]),
                    line_color_main, 6)
            cv.line(image, tuple(landmark_point[9]), tuple(landmark_point[13]),
                    line_color_sub, 2)
            cv.line(image, tuple(landmark_point[13]), tuple(landmark_point[17]),
                    line_color_main, 6)
            cv.line(image, tuple(landmark_point[13]), tuple(landmark_point[17]),
                    line_color_sub, 2)
            cv.line(image, tuple(landmark_point[17]), tuple(landmark_point[0]),
                    line_color_main, 6)
            cv.line(image, tuple(landmark_point[17]), tuple(landmark_point[0]),
                    line_color_sub, 2)
        
        # Key Points
        for index, landmark in enumerate(landmark_point):
            if index == 0:  # 手首1
                cv.circle(image, (landmark[0], landmark[1]), 5, point_color_sub, -1)
                cv.circle(image, (landmark[0], landmark[1]), 5, point_color_main, 1)
            if index == 1:  # 手首2
                cv.circle(image, (landmark[0], landmark[1]), 5, point_color_sub, -1)
                cv.circle(image, (landmark[0], landmark[1]), 5, point_color_main, 1)
            if index == 2:  # 親指：付け根
                cv.circle(image, (landmark[0], landmark[1]), 5, point_color_sub, -1)
                cv.circle(image, (landmark[0], landmark[1]), 5, point_color_main, 1)
            if index == 3:  # 親指：第1関節
                cv.circle(image, (landmark[0], landmark[1]), 5, point_color_sub, -1)
                cv.circle(image, (landmark[0], landmark[1]), 5, point_color_main, 1)
            if index == 4:  # 親指：指先
                cv.circle(image, (landmark[0], landmark[1]), 8, point_color_sub, -1)
                cv.circle(image, (landmark[0], landmark[1]), 8, point_color_main, 1)
            if index == 5:  # 人差指：付け根
                cv.circle(image, (landmark[0], landmark[1]), 5, point_color_sub, -1)
                cv.circle(image, (landmark[0], landmark[1]), 5, point_color_main, 1)
            if index == 6:  # 人差指：第2関節
                cv.circle(image, (landmark[0], landmark[1]), 5, point_color_sub, -1)
                cv.circle(image, (landmark[0], landmark[1]), 5, point_color_main, 1)
            if index == 7:  # 人差指：第1関節
                cv.circle(image, (landmark[0], landmark[1]), 5, point_color_sub, -1)
                cv.circle(image, (landmark[0], landmark[1]), 5, point_color_main, 1)
            if index == 8:  # 人差指：指先
                cv.circle(image, (landmark[0], landmark[1]), 8, point_color_sub, -1)
                cv.circle(image, (landmark[0], landmark[1]), 8, point_color_main, 1)
            if index == 9:  # 中指：付け根
                cv.circle(image, (landmark[0], landmark[1]), 5, point_color_sub, -1)
                cv.circle(image, (landmark[0], landmark[1]), 5, point_color_main, 1)
            if index == 10:  # 中指：第2関節
                cv.circle(image, (landmark[0], landmark[1]), 5, point_color_sub, -1)
                cv.circle(image, (landmark[0], landmark[1]), 5, point_color_main, 1)
            if index == 11:  # 中指：第1関節
                cv.circle(image, (landmark[0], landmark[1]), 5, point_color_sub, -1)
                cv.circle(image, (landmark[0], landmark[1]), 5, point_color_main, 1)
            if index == 12:  # 中指：指先
                cv.circle(image, (landmark[0], landmark[1]), 8, point_color_sub, -1)
                cv.circle(image, (landmark[0], landmark[1]), 8, point_color_main, 1)
            if index == 13:  # 薬指：付け根
                cv.circle(image, (landmark[0], landmark[1]), 5, point_color_sub, -1)
                cv.circle(image, (landmark[0], landmark[1]), 5, point_color_main, 1)
            if index == 14:  # 薬指：第2関節
                cv.circle(image, (landmark[0], landmark[1]), 5, point_color_sub, -1)
                cv.circle(image, (landmark[0], landmark[1]), 5, point_color_main, 1)
            if index == 15:  # 薬指：第1関節
                cv.circle(image, (landmark[0], landmark[1]), 5, point_color_sub, -1)
                cv.circle(image, (landmark[0], landmark[1]), 5, point_color_main, 1)
            if index == 16:  # 薬指：指先
                cv.circle(image, (landmark[0], landmark[1]), 8, point_color_sub, -1)
                cv.circle(image, (landmark[0], landmark[1]), 8, point_color_main, 1)
            if index == 17:  # 小指：付け根
                cv.circle(image, (landmark[0], landmark[1]), 5, point_color_sub, -1)
                cv.circle(image, (landmark[0], landmark[1]), 5, point_color_main, 1)
            if index == 18:  # 小指：第2関節
                cv.circle(image, (landmark[0], landmark[1]), 5, point_color_sub, -1)
                cv.circle(image, (landmark[0], landmark[1]), 5, point_color_main, 1)
            if index == 19:  # 小指：第1関節
                cv.circle(image, (landmark[0], landmark[1]), 5, point_color_sub, -1)
                cv.circle(image, (landmark[0], landmark[1]), 5, point_color_main, 1)
            if index == 20:  # 小指：指先
                cv.circle(image, (landmark[0], landmark[1]), 8, point_color_sub, -1)
                cv.circle(image, (landmark[0], landmark[1]), 8, point_color_main, 1)
        
        return image
    
    def draw_bounding_rect(self, use_brect, image, brect):
        if use_brect:
            # Outer rectangle
            cv.rectangle(image, (brect[0], brect[1]), (brect[2], brect[3]),
                         (0, 0, 0), 1)
        
        return image
    
    def draw_info_text(self, image, brect, handedness, hand_sign_text, finger_gesture_text):
        cv.rectangle(image, (brect[0], brect[1]), (brect[2], brect[1] - 22),
                     (0, 0, 0), -1)
        
        info_text = handedness.classification[0].label[0:]
        if hand_sign_text != "":
            info_text = info_text + ':' + hand_sign_text
        cv.putText(image, info_text, (brect[0] + 5, brect[1] - 4),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv.LINE_AA)
        
        if finger_gesture_text != "":
            cv.putText(image, "Finger Gesture:" + finger_gesture_text, (10, 60),
                       cv.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4, cv.LINE_AA)
            cv.putText(image, "Finger Gesture:" + finger_gesture_text, (10, 60),
                       cv.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv.LINE_AA)
        
        return image
    
    def draw_point_history(self, image, point_history):
        for index, point in enumerate(point_history):
            if point[0] != 0 and point[1] != 0:
                cv.circle(image, (point[0], point[1]), 1 + int(index / 2),
                          (152, 251, 152), 2)
        
        return image
    
    def draw_info(self, image, fps, mode, number):
        cv.putText(image, "FPS:" + str(fps), (10, 30), cv.FONT_HERSHEY_SIMPLEX,
                   1.0, (0, 0, 0), 4, cv.LINE_AA)
        cv.putText(image, "FPS:" + str(fps), (10, 30), cv.FONT_HERSHEY_SIMPLEX,
                   1.0, (255, 255, 255), 2, cv.LINE_AA)
        
        mode_string = ['Logging Key Point', 'Logging Point History']
        if 1 <= mode <= 2:
            cv.putText(image, "MODE:" + mode_string[mode - 1], (10, 90),
                       cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv.LINE_AA)
            if 0 <= number <= 9:
                cv.putText(image, "NUM:" + str(number), (10, 110),
                           cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv.LINE_AA)
        return image
    
    def draw_authorization_message(self, image):
        # Get image dimensions
        height, width = image.shape[:2]
        
        # Draw green "AUTHORIZED" message in the center
        auth_text = "AUTHORIZED"
        text_size = cv.getTextSize(auth_text, cv.FONT_HERSHEY_SIMPLEX, 2.0, 4)[0]
        text_x = (width - text_size[0]) // 2
        text_y = (height + text_size[1]) // 2
        
        # Draw background rectangle for better visibility
        padding = 20
        cv.rectangle(image,
                     (text_x - padding, text_y - text_size[1] - padding),
                     (text_x + text_size[0] + padding, text_y + padding),
                     (0, 150, 0), -1)
        
        # Draw border
        cv.rectangle(image,
                     (text_x - padding, text_y - text_size[1] - padding),
                     (text_x + text_size[0] + padding, text_y + padding),
                     (0, 255, 0), 3)
        
        # Draw the text with shadow effect
        cv.putText(image, auth_text, (text_x + 2, text_y + 2),
                   cv.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 6, cv.LINE_AA)
        cv.putText(image, auth_text, (text_x, text_y),
                   cv.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 4, cv.LINE_AA)
        
        return image
    
    def draw_timer_info(self, image, remaining_time):
        """Draw timer information on the image"""
        # Get image dimensions
        height, width = image.shape[:2]
        
        # Format remaining time
        minutes = int(remaining_time // 60)
        seconds = int(remaining_time % 60)
        time_text = f"Time Remaining: {minutes:02d}:{seconds:02d}"
        
        # Calculate responsive font scale based on image width
        base_width = 1280  # Base width for scaling
        font_scale = max(0.8, min(1.5, width / base_width * 1.0))  # Responsive scaling
        
        # Draw background rectangle for timer
        text_size = cv.getTextSize(time_text, cv.FONT_HERSHEY_SIMPLEX, font_scale, 2)[0]
        timer_x = int(10 * font_scale)
        timer_y = height - int(50 * font_scale)
        
        # Background rectangle
        padding = int(10 * font_scale)
        cv.rectangle(image,
                      (timer_x - padding, timer_y - text_size[1] - padding),
                      (timer_x + text_size[0] + padding, timer_y + padding),
                      (0, 0, 0), -1)
        
        # Border
        cv.rectangle(image,
                      (timer_x - padding, timer_y - text_size[1] - padding),
                      (timer_x + text_size[0] + padding, timer_y + padding),
                      (255, 255, 255), int(2 * font_scale))
        
        # Choose color based on remaining time
        if remaining_time > 20:
            color = (0, 255, 0)  # Green
        elif remaining_time > 5:
            color = (0, 255, 255)  # Yellow
        else:
            color = (0, 0, 255)  # Red
        
        # Draw the text
        cv.putText(image, time_text, (timer_x, timer_y),
                    cv.FONT_HERSHEY_SIMPLEX, font_scale, color, int(2 * font_scale), cv.LINE_AA)
        
        return image
    
    def draw_timeout_warning(self, image):
        """Draw timeout warning message on the image"""
        # Get image dimensions
        height, width = image.shape[:2]
        
        # Warning message
        warning_text = "TIME OUT - OK SIGN NOT DETECTED"
        sub_text = "Press ESC to close"
        
        # Calculate responsive font scale based on image width
        base_width = 1280  # Base width for scaling
        font_scale = max(0.8, min(2.0, width / base_width * 1.2))  # Responsive scaling
        sub_font_scale = max(0.6, min(1.5, width / base_width * 0.9))  # Responsive scaling for sub text
        
        # Calculate text positions with responsive sizing
        text_size = cv.getTextSize(warning_text, cv.FONT_HERSHEY_SIMPLEX, font_scale, 4)[0]
        sub_text_size = cv.getTextSize(sub_text, cv.FONT_HERSHEY_SIMPLEX, sub_font_scale, 2)[0]
        
        # Ensure text fits within image bounds
        max_text_width = width * 0.9  # Use 90% of image width
        if text_size[0] > max_text_width:
            font_scale = font_scale * (max_text_width / text_size[0])
            text_size = cv.getTextSize(warning_text, cv.FONT_HERSHEY_SIMPLEX, font_scale, 4)[0]
        
        if sub_text_size[0] > max_text_width:
            sub_font_scale = sub_font_scale * (max_text_width / sub_text_size[0])
            sub_text_size = cv.getTextSize(sub_text, cv.FONT_HERSHEY_SIMPLEX, sub_font_scale, 2)[0]
        
        text_x = (width - text_size[0]) // 2
        text_y = (height + text_size[1]) // 2
        
        sub_x = (width - sub_text_size[0]) // 2
        sub_y = text_y + text_size[1] + int(30 * font_scale)  # Responsive spacing
        
        # Calculate responsive padding
        padding = int(20 * font_scale)
        
        # Draw background rectangle for better visibility
        cv.rectangle(image,
                      (text_x - padding, text_y - text_size[1] - padding),
                      (sub_x + sub_text_size[0] + padding, sub_y + padding),
                      (0, 0, 0), -1)
        
        # Draw border
        cv.rectangle(image,
                      (text_x - padding, text_y - text_size[1] - padding),
                      (sub_x + sub_text_size[0] + padding, sub_y + padding),
                      (0, 0, 255), int(3 * font_scale))
        
        # Draw the warning text with shadow effect
        cv.putText(image, warning_text, (text_x + 2, text_y + 2),
                    cv.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), int(4 * font_scale), cv.LINE_AA)
        cv.putText(image, warning_text, (text_x, text_y),
                    cv.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 255), int(3 * font_scale), cv.LINE_AA)
        
        # Draw sub text
        cv.putText(image, sub_text, (sub_x + 2, sub_y + 2),
                    cv.FONT_HERSHEY_SIMPLEX, sub_font_scale, (0, 0, 0), int(3 * sub_font_scale), cv.LINE_AA)
        cv.putText(image, sub_text, (sub_x, sub_y),
                    cv.FONT_HERSHEY_SIMPLEX, sub_font_scale, (255, 255, 255), int(2 * sub_font_scale), cv.LINE_AA)
        
        return image
    
    
    # Keep the original main function for standalone execution
def get_args():
    parser = argparse.ArgumentParser()
    
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--width", help='cap width', type=int, default=960)
    parser.add_argument("--height", help='cap height', type=int, default=540)
    
    parser.add_argument('--use_static_image_mode', action='store_true')
    parser.add_argument("--min_detection_confidence",
                        help='min_detection_confidence',
                        type=float,
                        default=0.7)
    parser.add_argument("--min_tracking_confidence",
                        help='min_tracking_confidence',
                        type=int,
                        default=0.5)
    
    args = parser.parse_args()
    
    return args


def main():
    # Argument parsing
    args = get_args()
    
    # Create and run hand gesture recognition
    hand_gesture = HandGestureRecognition()
    hand_gesture.cap_device = args.device
    hand_gesture.cap_width = args.width
    hand_gesture.cap_height = args.height
    hand_gesture.use_static_image_mode = args.use_static_image_mode
    hand_gesture.min_detection_confidence = args.min_detection_confidence
    hand_gesture.min_tracking_confidence = args.min_tracking_confidence
    
    try:
        hand_gesture.start_recognition()
        # Keep running until manually stopped
        while hand_gesture.is_running:
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("Stopping hand gesture recognition...")
    finally:
        hand_gesture.stop_recognition()


if __name__ == '__main__':
    main()