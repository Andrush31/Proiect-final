import customtkinter as ctk
import cv2
import numpy as np
import os
from deepface import DeepFace
import threading

import time
import queue
from concurrent.futures import ThreadPoolExecutor
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set appearance mode and theme
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class EmbeddingCache:
    def __init__(self, max_size=50):
        self.cache = {}
        self.max_size = max_size
        self.access_times = {}

    def get_cache_key(self, face_img):
        return hash(face_img.tobytes())

    def get(self, face_img):
        key = self.get_cache_key(face_img)
        if key in self.cache:
            self.access_times[key] = time.time()
            return self.cache[key]
        return None

    def put(self, face_img, embedding):
        key = self.get_cache_key(face_img)

        if len(self.cache) >= self.max_size:
            oldest_key = min(self.access_times, key=self.access_times.get)
            del self.cache[oldest_key]
            del self.access_times[oldest_key]

        self.cache[key] = embedding
        self.access_times[key] = time.time()


class PerformanceMonitor:
    def __init__(self):
        self.frame_count = 0
        self.start_time = time.time()
        self.processing_times = []

    def log_frame_processing(self, processing_time):
        self.frame_count += 1
        self.processing_times.append(processing_time)

        if len(self.processing_times) > 100:
            self.processing_times.pop(0)

    def get_stats(self):
        current_time = time.time()
        elapsed = current_time - self.start_time
        fps = self.frame_count / elapsed if elapsed > 0 else 0
        avg_processing = sum(self.processing_times) / len(self.processing_times) if self.processing_times else 0

        return {
            'fps': fps,
            'avg_processing_time': avg_processing,
            'total_frames': self.frame_count
        }


class Database:
    def __init__(self, gui):
        self.gui = gui
        self.database = {}

    def load_database_async(self):
        if not self.gui.is_running:
            self.gui.load_db_btn.configure(state="disabled", text="Loading...")
            self.gui.update_status("Loading database...", "orange")
            self.gui.update_progress(0)

            # Run database loading in a separate thread
            threading.Thread(target=self.load_database, daemon=True).start()

    def calculate_average_distance(self, embeddings):
        """Calculate average distance between all pairs of embeddings for a person"""
        if len(embeddings) < 2:
            return 0.0
        total = 0
        count = 0
        for i in range(len(embeddings)):
            for j in range(i + 1, len(embeddings)):
                total += np.linalg.norm(embeddings[i] - embeddings[j])
                count += 1
        return total / count if count > 0 else 0.0

    def load_database(self, dataset_path="dataset-test"):
        """Load face embeddings from the dataset directory"""
        self.database = {}
        stats_info = []

        try:
            if not os.path.exists(dataset_path):
                raise FileNotFoundError(f"Dataset directory not found at {dataset_path}")

            persons = [p for p in os.listdir(dataset_path)
                       if os.path.isdir(os.path.join(dataset_path, p))]
            total_persons = len(persons)

            if total_persons == 0:
                raise ValueError("No person folders found in dataset")

            for idx, person_name in enumerate(persons):
                person_folder = os.path.join(dataset_path, person_name)
                progress = (idx + 1) / total_persons
                self.gui.update_progress(progress)
                self.gui.update_status(f"Processing {person_name}... ({idx + 1}/{total_persons})", "orange")

                embeddings_list = []
                image_files = [f for f in os.listdir(person_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

                for image_name in image_files:
                    image_path = os.path.join(person_folder, image_name)
                    try:
                        reps = DeepFace.represent(
                            img_path=image_path,
                            model_name='Facenet',
                            enforce_detection=True,
                            detector_backend='mtcnn',
                            align=True
                        )
                        if reps and isinstance(reps, list):
                            embedding = np.array(reps[0]["embedding"])
                            embedding = embedding / np.linalg.norm(embedding)  # Normalize
                            embeddings_list.append(embedding)
                    except Exception as e:
                        logger.warning(f"Error processing {image_path}: {e}")

                if embeddings_list:
                    self.database[person_name.lower()] = embeddings_list
                    avg_distance = self.calculate_average_distance(embeddings_list)
                    stats_info.append(f"{person_name}: {len(embeddings_list)} images, avg distance: {avg_distance:.4f}")

            # Update UI on success
            self.gui.db_status_label.configure(text="Loaded successfully", text_color="green")
            self.gui.db_count_label.configure(text=f"{len(self.database)} persons loaded")
            self.gui.update_status("Database loaded successfully!", "green")

            # Update statistics
            self.gui.stats_text.delete("0.0", "end")
            self.gui.stats_text.insert("0.0", "\n".join(stats_info))

        except Exception as e:
            self.gui.update_status(f"Error: {str(e)}", "red")
            logger.error(f"Database loading error: {e}")
        finally:
            self.gui.load_db_btn.configure(state="normal", text="Reload Database")
            if self.database:
                self.gui.start_btn.configure(state="normal")
            self.gui.update_progress(1.0)


class FaceRecognition:
    def __init__(self, gui, database):
        self.gui = gui
        self.database = database
        self.frame_queue = queue.Queue(maxsize=3)  # Reduced queue size
        self.result_queue = queue.Queue(maxsize=3)
        self.stop_event = threading.Event()
        self.thread_pool = ThreadPoolExecutor(max_workers=2)  # Reduced workers
        self.capture_thread = None
        self.processing_thread = None
        self.display_thread = None
        self.embedding_cache = None
        self.performance_monitor = None
        self.recognition_stats = {"authorized": 0, "unauthorized": 0}
        self.last_face_time = 0
        self.face_detection_interval = 0.5  # Seconds between face detections when no face is found

    def find_closest_face(self, embedding, threshold=0.7):
        """Find the closest match in the database for the given embedding"""
        embedding = embedding / np.linalg.norm(embedding)  # Normalize input
        min_dist = float('inf')
        identity = "Unknown"

        for name, embeddings_list in self.database.database.items():
            for db_emb in embeddings_list:
                db_emb_normalized = db_emb / np.linalg.norm(db_emb)  # Normalize DB embedding
                dist = np.linalg.norm(embedding - db_emb_normalized)
                if dist < min_dist:
                    min_dist = dist
                    identity = name

        if min_dist > threshold:
            identity = "Unknown"

        return identity, min_dist

    def analyze_face_attributes(self, face_img):
        """Analyze emotion and gender of a face"""
        try:
            analysis = DeepFace.analyze(
                img_path=face_img,
                actions=['emotion', 'gender'],
                enforce_detection=False,
                detector_backend='mtcnn'
            )
            if isinstance(analysis, list):
                return analysis[0]  # Return first face analysis
            return analysis
        except Exception as e:
            logger.warning(f"Error in face analysis: {e}")
            return None

    def toggle_recognition(self):
        if not self.gui.is_running:
            self.gui.is_running = True
            self.gui.start_btn.configure(text="Stop Recognition")
            self.start_recognition()
        else:
            self.gui.is_running = False
            self.gui.start_btn.configure(text="Start Recognition")
            self.stop_recognition()

    def start_recognition(self):
        """Start the face recognition process"""
        self.embedding_cache = EmbeddingCache(max_size=100)
        self.performance_monitor = PerformanceMonitor()
        self.recognition_stats = {"authorized": 0, "unauthorized": 0}
        self.stop_event.clear()

        # Start all threads
        self.capture_thread = threading.Thread(target=self.capture_frames, daemon=True)
        self.processing_thread = threading.Thread(target=self.process_frames, daemon=True)
        self.display_thread = threading.Thread(target=self.display_results, daemon=True)

        self.capture_thread.start()
        self.processing_thread.start()
        self.display_thread.start()

        # Update UI
        self.gui.update_status("Recognition running with optimized threading", "green")
        self.start_stats_update()

    def stop_recognition(self):
        """Stop the recognition system"""
        self.stop_event.set()

        # Clear queues
        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                break

        while not self.result_queue.empty():
            try:
                self.result_queue.get_nowait()
            except queue.Empty:
                break

        # Wait for threads to finish
        if self.capture_thread and self.capture_thread.is_alive():
            self.capture_thread.join(timeout=1.0)
        if self.processing_thread and self.processing_thread.is_alive():
            self.processing_thread.join(timeout=1.0)
        if self.display_thread and self.display_thread.is_alive():
            self.display_thread.join(timeout=1.0)

        # Release camera
        if hasattr(self.gui, 'cap') and self.gui.cap:
            self.gui.cap.release()
        cv2.destroyAllWindows()

        # Update UI
        self.gui.update_status("Recognition stopped", "red")

    def capture_frames(self):
        """Optimized frame capture with reduced resolution and FPS control"""
        try:
            self.gui.cap = cv2.VideoCapture(0)
            if not self.gui.cap.isOpened():
                raise RuntimeError("Could not open camera")

            # Set camera resolution to 640x480 (reduces processing load)
            self.gui.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.gui.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

            # Limit frame rate to 15-20 FPS
            target_fps = 20
            frame_delay = 1.0 / target_fps
            last_time = time.time()

            while not self.stop_event.is_set():
                current_time = time.time()
                if current_time - last_time < frame_delay:
                    time.sleep(0.001)  # Small sleep to prevent busy waiting
                    continue

                last_time = current_time

                ret, frame = self.gui.cap.read()
                if not ret:
                    break

                # Skip frames if queue is full to prevent backlog
                if self.frame_queue.qsize() < 2:
                    self.frame_queue.put(frame)
                else:
                    # Drop frame if queue is full
                    try:
                        self.frame_queue.get_nowait()  # Discard oldest frame
                        self.frame_queue.put(frame)  # Add newest frame
                    except queue.Empty:
                        pass

        except Exception as e:
            logger.error(f"Capture error: {e}")
            self.stop_event.set()
        finally:
            if hasattr(self.gui, 'cap') and self.gui.cap:
                self.gui.cap.release()

    def process_frames(self):
        """Optimized frame processing with selective face detection"""
        try:
            threshold = float(self.gui.threshold_var.get())
            skip_frames = 1  # Process every other frame
            frame_counter = 0
            last_face_detected = False
            last_face_time = 0

            while not self.stop_event.is_set():
                try:
                    frame = self.frame_queue.get(timeout=1.0)
                    frame_counter += 1

                    # Skip some frames to reduce processing load
                    if frame_counter % (skip_frames + 1) != 0 and not last_face_detected:
                        continue

                    start_time = time.time()
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                    # Only detect faces if we haven't found one recently
                    current_time = time.time()
                    if last_face_detected or (current_time - last_face_time) > self.face_detection_interval:
                        faces = DeepFace.extract_faces(
                            img_path=rgb_frame,
                            detector_backend='opencv',  # Faster but less accurate than mtcnn
                            enforce_detection=False,
                            align=True
                        )

                        face_data = []
                        if faces and len(faces) > 0:
                            last_face_detected = True
                            last_face_time = current_time

                            for face in faces:
                                if 'facial_area' in face:
                                    x, y, w, h = face['facial_area']['x'], face['facial_area']['y'], \
                                        face['facial_area']['w'], face['facial_area']['h']

                                    # Get face image
                                    face_img = rgb_frame[y:y + h, x:x + w]

                                    # Check cache first
                                    embedding = self.embedding_cache.get(face_img)
                                    if embedding is None:
                                        # Get embedding if not in cache
                                        try:
                                            reps = DeepFace.represent(
                                                img_path=face_img,
                                                model_name='Facenet',
                                                enforce_detection=False,
                                                detector_backend='skip',
                                                align=False
                                            )
                                            if reps and isinstance(reps, list):
                                                embedding = np.array(reps[0]["embedding"])
                                                embedding = embedding / np.linalg.norm(embedding)
                                                self.embedding_cache.put(face_img, embedding)
                                        except Exception as e:
                                            logger.warning(f"Embedding error: {e}")
                                            continue

                                    if embedding is not None:
                                        identity, distance = self.find_closest_face(embedding, threshold)

                                        # Analyze attributes only for recognized faces
                                        attributes = None
                                        if identity != "Unknown":
                                            attributes = self.analyze_face_attributes(face_img)

                                        face_data.append({
                                            'position': (x, y, w, h),
                                            'name': identity,
                                            'distance': distance,
                                            'attributes': attributes
                                        })

                                        # Update stats
                                        if identity != "Unknown":
                                            self.recognition_stats["authorized"] += 1
                                        else:
                                            self.recognition_stats["unauthorized"] += 1
                        else:
                            last_face_detected = False

                        # Put results in queue
                        if self.result_queue.qsize() < 2:  # Keep queue small
                            self.result_queue.put((frame, face_data))
                    else:
                        # If we're skipping face detection, just display the frame
                        if self.result_queue.qsize() < 2:
                            self.result_queue.put((frame, []))

                    # Log performance
                    processing_time = time.time() - start_time
                    self.performance_monitor.log_frame_processing(processing_time)

                except queue.Empty:
                    continue
                except Exception as e:
                    logger.error(f"Process error: {e}")
                    continue

        except Exception as e:
            logger.error(f"Process thread error: {e}")
            self.stop_event.set()

    def display_results(self):
        """Display processed frames with annotations"""
        try:
            while not self.stop_event.is_set():
                try:
                    frame, face_data = self.result_queue.get(timeout=1.0)

                    for data in face_data:
                        x, y, w, h = data['position']
                        name = data['name']
                        dist = data['distance']
                        attributes = data['attributes']

                        confidence = max(0, 1.0 - min(dist, 1.0))

                        if name == "Unknown":
                            color = (0, 0, 255)  # Red
                            label = f"Unauthorized ({confidence * 100:.1f}%)"
                        else:
                            color = (0, 255, 0)  # Green
                            label = f"{name.title()} ({confidence * 100:.1f}%)"

                        # Draw rectangle
                        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

                        # Draw label background
                        cv2.rectangle(frame, (x, y + h + 40), (x + w, y + h), color, cv2.FILLED)

                        # Put text
                        font = cv2.FONT_HERSHEY_DUPLEX
                        cv2.putText(frame, label, (x + 6, y + h + 16), font, 0.5, (255, 255, 255), 1)

                        # Put attributes if available
                        if attributes:
                            emotion = attributes.get('dominant_emotion', 'unknown')
                            gender = attributes.get('dominant_gender', 'unknown')
                            attr_text = f"{emotion}, {gender}"
                            cv2.putText(frame, attr_text, (x + 6, y + h + 36), font, 0.5, (255, 255, 255), 1)

                    # Display frame
                    cv2.imshow("BEKO Face Recognition System", frame)
                    if cv2.waitKey(1) == 27:  # ESC key
                        self.stop_event.set()

                except queue.Empty:
                    continue
                except Exception as e:
                    logger.error(f"Display error: {e}")

        except Exception as e:
            logger.error(f"Display thread error: {e}")
            self.stop_event.set()
        finally:
            cv2.destroyAllWindows()

    def start_stats_update(self):
        """Start periodic stats updates"""

        def update_stats():
            if not self.stop_event.is_set():
                try:
                    stats = self.performance_monitor.get_stats()
                    stats_text = f"FPS: {stats['fps']:.1f}\n"
                    stats_text += f"Authorized: {self.recognition_stats['authorized']}\n"
                    stats_text += f"Unauthorized: {self.recognition_stats['unauthorized']}\n"
                    stats_text += f"Total Frames: {stats['total_frames']}\n"
                    stats_text += f"Avg Processing: {stats['avg_processing_time']:.3f}s"

                    self.gui.stats_text.delete("0.0", "end")
                    self.gui.stats_text.insert("0.0", stats_text)
                except Exception as e:
                    logger.error(f"Stats update error: {e}")

                # Schedule next update
                self.gui.root.after(1000, update_stats)

        # Start first update
        self.gui.root.after(100, update_stats)