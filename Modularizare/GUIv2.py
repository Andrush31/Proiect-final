# Import necessary libraries
import customtkinter as ctk
import cv2
import numpy as np
import os
from deepface import DeepFace
import threading
import modal
import Anom
import shoes_detection3
import app2
import multiprocessing
from PIL import Image
import traceback
import time
import queue
from concurrent.futures import ThreadPoolExecutor
import logging


class GUI:
    def __init__(self):
        # Suppress TensorFlow warnings
        import os
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Hide INFO and WARNING messages

        # First create the root window
        self.root = ctk.CTk()
        self.root.title("BEKO Hand Gesture Recognition System")
        self.root.geometry("1200x800")
        self.root.minsize(1100, 700)

        # Initialize all non-GUI attributes
        self.anom = None
        self.anom_thread = None
        self.anom_process = None
        self.anom_running = False
        self.is_running = False
        self.cap = None
        self.recognition_thread = None
        self.beko_logo = None
        self.shoes_detector = None
        self.shoes_thread = None
        self.shoes_running = False
        self.shoes_cap = None  # Separate capture for shoes detection
        self.stop_shoes_event = threading.Event()  # Event for clean shutdown

        # Initialize database and hand gesture recognition BEFORE creating widgets
        self.database = modal.Database(self)
        self.hand_gesture_recognition = app2.HandGestureRecognition(self)

        # Initialize Tkinter variables
        self.timestamp_var = ctk.BooleanVar(value=True)
        self.threshold_var = ctk.StringVar(value="0.7")
        self.anom_sensitivity_var = ctk.StringVar(value="0.8")
        self.shoes_confidence_var = ctk.StringVar(value="0.5")

        # Configure grid layout
        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_columnconfigure(1, weight=1)
        self.root.grid_columnconfigure(2, weight=1)
        self.root.grid_rowconfigure(0, weight=3)
        self.root.grid_rowconfigure(1, weight=1)

        # Set up proper window close handler
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        # Now create GUI elements
        self.load_beko_logo()
        self.create_main_frames()
        self.create_widgets()  # This will now have access to self.database
        self.create_app_frame_1()
        self.create_app_frame_2()
        self.create_unified_console()

        ctk.set_default_color_theme("dark-blue")

    def load_beko_logo(self):
        try:
            logo_path = "bekologo.png"
            if os.path.exists(logo_path):
                pil_image = Image.open(logo_path)
                aspect_ratio = pil_image.width / pil_image.height
                new_height = 60
                new_width = int(new_height * aspect_ratio)
                pil_image = pil_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
                self.beko_logo = ctk.CTkImage(light_image=pil_image, dark_image=pil_image, size=(new_width, new_height))
            else:
                print("BEKO logo not found.")
                self.beko_logo = None
        except Exception as e:
            print(f"Error loading BEKO logo: {e}")
            self.beko_logo = None

    def create_main_frames(self):
        self.main_frame = ctk.CTkFrame(self.root)
        self.main_frame.grid(row=0, column=0, sticky="nsew", padx=(20, 10), pady=20)
        self.main_frame.grid_columnconfigure(0, weight=1)
        self.main_frame.grid_rowconfigure(1, weight=1)

        self.app_frame_1 = ctk.CTkFrame(self.root)
        self.app_frame_1.grid(row=0, column=1, sticky="nsew", padx=10, pady=20)
        self.app_frame_1.grid_columnconfigure(0, weight=1)
        self.app_frame_1.grid_rowconfigure(1, weight=1)

        self.app_frame_2 = ctk.CTkFrame(self.root)
        self.app_frame_2.grid(row=0, column=2, sticky="nsew", padx=(10, 20), pady=20)
        self.app_frame_2.grid_columnconfigure(0, weight=1)
        self.app_frame_2.grid_rowconfigure(1, weight=1)

    def create_widgets(self):
        # Header Section
        header_frame = ctk.CTkFrame(self.main_frame)
        header_frame.grid(row=0, column=0, sticky="ew", padx=20, pady=(20, 15))
        header_frame.grid_columnconfigure(1, weight=1)

        title_frame = ctk.CTkFrame(header_frame, fg_color="transparent")
        title_frame.grid(row=0, column=1, sticky="ew", pady=5)
        title_frame.grid_columnconfigure(0, weight=1)

        title_label = ctk.CTkLabel(
            title_frame,
            text="Hand Gesture Recognition",
            font=ctk.CTkFont(size=24, weight="bold")
        )
        title_label.grid(row=0, column=0, sticky="ew")

        subtitle_label = ctk.CTkLabel(
            title_frame,
            text="AI-Powered Hand Gesture Recognition",
            font=ctk.CTkFont(size=12),
            text_color="gray70"
        )
        subtitle_label.grid(row=1, column=0, sticky="ew", pady=(2, 0))

        # Control Panel
        control_frame = ctk.CTkFrame(self.main_frame)
        control_frame.grid(row=1, column=0, sticky="nsew", padx=20, pady=(0, 15))
        control_frame.grid_columnconfigure(0, weight=1)

        # Model Info
        model_info_frame = ctk.CTkFrame(control_frame)
        model_info_frame.grid(row=0, column=0, sticky="ew", padx=20, pady=15)
        model_info_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            model_info_frame,
            text="Hand Gesture Model Status",
            font=ctk.CTkFont(size=14, weight="bold")
        ).grid(row=0, column=0, pady=(15, 5))

        self.model_status_label = ctk.CTkLabel(
            model_info_frame,
            text="Ready",
            text_color="green"
        )
        self.model_status_label.grid(row=1, column=0, pady=(0, 5))

        self.model_info_label = ctk.CTkLabel(
            model_info_frame,
            text="MediaPipe + Custom Classifiers"
        )
        self.model_info_label.grid(row=2, column=0, pady=(0, 15))

        # Statistics Frame
        stats_frame = ctk.CTkFrame(control_frame)
        stats_frame.grid(row=3, column=0, sticky="ew", padx=20, pady=(0, 15))
        stats_frame.grid_columnconfigure(0, weight=1)

        # Statistics section title
        ctk.CTkLabel(
            stats_frame,
            text="Gesture Recognition Statistics",
            font=ctk.CTkFont(size=14, weight="bold")
        ).grid(row=0, column=0, pady=(15, 10))

        # Add this statistics textbox
        self.stats_text = ctk.CTkTextbox(stats_frame, height=100)
        self.stats_text.grid(row=1, column=0, sticky="ew", padx=20, pady=(0, 15))
        self.stats_text.insert("0.0", "Hand gesture recognition statistics will appear here...")

        # Control Buttons
        button_frame = ctk.CTkFrame(control_frame)
        button_frame.grid(row=1, column=0, sticky="ew", padx=20, pady=(0, 15))
        button_frame.grid_columnconfigure(0, weight=1)

        self.start_btn = ctk.CTkButton(
            button_frame,
            text="Start Hand Gesture Recognition",
            command=self.toggle_hand_gesture_recognition,
            height=50,
            font=ctk.CTkFont(size=14, weight="bold")
        )
        self.start_btn.grid(row=0, column=0, pady=15, padx=20, sticky="ew")

        self.stop_btn = ctk.CTkButton(
            button_frame,
            text="Stop Hand Gesture Recognition",
            command=self.stop_hand_gesture_recognition,
            height=50,
            font=ctk.CTkFont(size=14, weight="bold")
        )
        self.stop_btn.grid(row=1, column=0, pady=(0, 15), padx=20, sticky="ew")

        # Settings
        settings_frame = ctk.CTkFrame(control_frame)
        settings_frame.grid(row=2, column=0, sticky="ew", padx=20, pady=(0, 15))
        settings_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            settings_frame,
            text="Settings",
            font=ctk.CTkFont(size=14, weight="bold")
        ).grid(row=0, column=0, pady=(15, 10))

        threshold_frame = ctk.CTkFrame(settings_frame)
        threshold_frame.grid(row=1, column=0, sticky="ew", padx=15, pady=10)
        threshold_frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(threshold_frame, text="Threshold:").grid(row=0, column=0, padx=10, pady=10)
        self.threshold_var = ctk.StringVar(value="0.7")
        self.threshold_entry = ctk.CTkEntry(threshold_frame, textvariable=self.threshold_var, width=80)
        self.threshold_entry.grid(row=0, column=1, padx=10, pady=10, sticky="ew")

        # Status Display
        status_frame = ctk.CTkFrame(self.main_frame)
        status_frame.grid(row=2, column=0, sticky="ew", padx=20, pady=(0, 15))
        status_frame.grid_columnconfigure(0, weight=1)

        self.status_label = ctk.CTkLabel(
            status_frame,
            text="Ready to start hand gesture recognition",
            font=ctk.CTkFont(size=12)
        )
        self.status_label.grid(row=0, column=0, pady=10)

        self.progress_bar = ctk.CTkProgressBar(status_frame)
        self.progress_bar.grid(row=1, column=0, sticky="ew", padx=20, pady=(0, 10))
        self.progress_bar.set(0)

    def create_app_frame_1(self):
        """Anomaly Detection Frame"""
        header_frame_1 = ctk.CTkFrame(self.app_frame_1)
        header_frame_1.grid(row=0, column=0, sticky="ew", padx=20, pady=(20, 15))
        header_frame_1.grid_columnconfigure(0, weight=1)

        title_label_1 = ctk.CTkLabel(
            header_frame_1,
            text="Anomaly Detection",
            font=ctk.CTkFont(size=24, weight="bold")
        )
        title_label_1.grid(row=0, column=0, pady=10)

        subtitle_label_1 = ctk.CTkLabel(
            header_frame_1,
            text="Machine Learning Tool for Industrial Safety",
            font=ctk.CTkFont(size=12),
            text_color="gray70"
        )
        subtitle_label_1.grid(row=1, column=0, pady=(2, 10))

        # Control Panel
        control_frame_1 = ctk.CTkFrame(self.app_frame_1)
        control_frame_1.grid(row=1, column=0, sticky="nsew", padx=20, pady=(0, 15))
        control_frame_1.grid_columnconfigure(0, weight=1)

        # Status Section
        status_info_frame = ctk.CTkFrame(control_frame_1)
        status_info_frame.grid(row=0, column=0, sticky="ew", padx=20, pady=15)
        status_info_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            status_info_frame,
            text="Detection Status",
            font=ctk.CTkFont(size=14, weight="bold")
        ).grid(row=0, column=0, pady=(15, 5))

        self.app1_status_label = ctk.CTkLabel(
            status_info_frame,
            text="System not running",
            text_color="orange"
        )
        self.app1_status_label.grid(row=1, column=0, pady=(0, 15))

        # Control Buttons
        button_frame_1 = ctk.CTkFrame(control_frame_1)
        button_frame_1.grid(row=1, column=0, sticky="ew", padx=20, pady=(0, 15))
        button_frame_1.grid_columnconfigure(0, weight=1)

        self.start_anom_btn = ctk.CTkButton(
            button_frame_1,
            text="Start Anomaly Recognition",
            command=self.Start_Anom,
            height=50,
            font=ctk.CTkFont(size=14, weight="bold")
        )
        self.start_anom_btn.grid(row=0, column=0, pady=15, padx=20, sticky="ew")

        self.stop_anom_btn = ctk.CTkButton(
            button_frame_1,
            text="Stop Anomaly Recognition",
            command=self.Stop_Anom,
            height=50,
            font=ctk.CTkFont(size=14, weight="bold")
        )
        self.stop_anom_btn.grid(row=1, column=0, pady=(0, 15), padx=20, sticky="ew")

        # Settings
        settings_frame_1 = ctk.CTkFrame(control_frame_1)
        settings_frame_1.grid(row=2, column=0, sticky="ew", padx=20, pady=(0, 15))
        settings_frame_1.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            settings_frame_1,
            text="Settings",
            font=ctk.CTkFont(size=14, weight="bold")
        ).grid(row=0, column=0, pady=(15, 10))

        sensitivity_frame = ctk.CTkFrame(settings_frame_1)
        sensitivity_frame.grid(row=1, column=0, sticky="ew", padx=15, pady=10)
        sensitivity_frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(sensitivity_frame, text="Sensitivity:").grid(row=0, column=0, padx=10, pady=10)
        self.anom_sensitivity_var = ctk.StringVar(value="0.8")
        sensitivity_entry = ctk.CTkEntry(sensitivity_frame, textvariable=self.anom_sensitivity_var, width=80)
        sensitivity_entry.grid(row=0, column=1, padx=10, pady=10, sticky="ew")

    def create_app_frame_2(self):
        """Safety Shoes Recognition Frame"""
        header_frame_2 = ctk.CTkFrame(self.app_frame_2)
        header_frame_2.grid(row=0, column=0, sticky="ew", padx=20, pady=(20, 15))
        header_frame_2.grid_columnconfigure(0, weight=1)

        title_label_2 = ctk.CTkLabel(
            header_frame_2,
            text="Safety Shoes Recognition",
            font=ctk.CTkFont(size=24, weight="bold")
        )
        title_label_2.grid(row=0, column=0, pady=10)

        subtitle_label_2 = ctk.CTkLabel(
            header_frame_2,
            text="Deep Learning Recognition",
            font=ctk.CTkFont(size=12),
            text_color="gray70"
        )
        subtitle_label_2.grid(row=1, column=0, pady=(2, 10))

        # Control Panel
        control_frame_2 = ctk.CTkFrame(self.app_frame_2)
        control_frame_2.grid(row=1, column=0, sticky="nsew", padx=20, pady=(0, 15))
        control_frame_2.grid_columnconfigure(0, weight=1)

        # Status Section
        status_info_frame_2 = ctk.CTkFrame(control_frame_2)
        status_info_frame_2.grid(row=0, column=0, sticky="ew", padx=20, pady=15)
        status_info_frame_2.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            status_info_frame_2,
            text="Detection Status",
            font=ctk.CTkFont(size=14, weight="bold")
        ).grid(row=0, column=0, pady=(15, 5))

        self.shoes_status_text = ctk.CTkLabel(
            status_info_frame_2,
            text="System not running",
            text_color="orange"
        )
        self.shoes_status_text.grid(row=1, column=0, pady=(0, 15))

        # Control Buttons
        button_frame_2 = ctk.CTkFrame(control_frame_2)
        button_frame_2.grid(row=1, column=0, sticky="ew", padx=20, pady=(0, 15))
        button_frame_2.grid_columnconfigure(0, weight=1)

        self.start_shoes_btn = ctk.CTkButton(
            button_frame_2,
            text="Start Shoes Detecting",
            command=self.Start_Shoes,
            height=50,
            font=ctk.CTkFont(size=14, weight="bold")
        )
        self.start_shoes_btn.grid(row=0, column=0, pady=15, padx=20, sticky="ew")

        self.stop_shoes_btn = ctk.CTkButton(
            button_frame_2,
            text="Stop Shoes Detecting",
            command=self.stop_shoes,
            height=50,
            font=ctk.CTkFont(size=14, weight="bold")
        )
        self.stop_shoes_btn.grid(row=1, column=0, pady=(0, 15), padx=20, sticky="ew")

        # Settings
        settings_frame_2 = ctk.CTkFrame(control_frame_2)
        settings_frame_2.grid(row=2, column=0, sticky="ew", padx=20, pady=(0, 15))
        settings_frame_2.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            settings_frame_2,
            text="Settings",
            font=ctk.CTkFont(size=14, weight="bold")
        ).grid(row=0, column=0, pady=(15, 10))

        confidence_frame = ctk.CTkFrame(settings_frame_2)
        confidence_frame.grid(row=1, column=0, sticky="ew", padx=15, pady=10)
        confidence_frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(confidence_frame, text="Confidence:").grid(row=0, column=0, padx=10, pady=10)
        self.shoes_confidence_var = ctk.StringVar(value="0.5")
        confidence_entry = ctk.CTkEntry(confidence_frame, textvariable=self.shoes_confidence_var, width=80)
        confidence_entry.grid(row=0, column=1, padx=10, pady=10, sticky="ew")

    def create_unified_console(self):
        """Create the unified console area"""
        console_frame = ctk.CTkFrame(self.root)
        console_frame.grid(row=1, column=0, columnspan=3, sticky="nsew", padx=20, pady=(0, 20))

        console_frame.grid_columnconfigure(0, weight=7)
        console_frame.grid_columnconfigure(1, weight=3)
        console_frame.grid_rowconfigure(0, weight=1)

        # Console Log Section
        console_log_frame = ctk.CTkFrame(console_frame)
        console_log_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        console_log_frame.grid_columnconfigure(0, weight=1)
        console_log_frame.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(
            console_log_frame,
            text="System Console",
            font=ctk.CTkFont(size=14, weight="bold")
        ).grid(row=0, column=0, pady=(5, 10), sticky="w")

        self.unified_console = ctk.CTkTextbox(console_log_frame)
        self.unified_console.grid(row=1, column=0, sticky="nsew")
        self.unified_console.insert("0.0", "System messages will appear here...")

        # Widgets Section
        widgets_frame = ctk.CTkFrame(console_frame)
        widgets_frame.grid(row=0, column=1, sticky="nsew")
        widgets_frame.grid_columnconfigure(0, weight=1)
        widgets_frame.grid_rowconfigure(0, weight=1)

        widgets_container = ctk.CTkFrame(widgets_frame, fg_color="transparent")
        widgets_container.pack(fill="both", expand=True, padx=10, pady=10)

        widgets_container.grid_columnconfigure(0, weight=1)
        widgets_container.grid_rowconfigure(0, weight=1)
        widgets_container.grid_rowconfigure(1, weight=1)

        # Buttons Column
        buttons_frame = ctk.CTkFrame(widgets_container, fg_color="transparent")
        buttons_frame.grid(row=0, column=0, sticky="nsw", pady=(0, 10))
        buttons_frame.grid_columnconfigure(0, weight=1)
        buttons_frame.grid_rowconfigure(0, weight=0)
        buttons_frame.grid_rowconfigure(1, weight=0)
        buttons_frame.grid_rowconfigure(2, weight=0)

        self.theme_label = ctk.CTkLabel(
            buttons_frame,
            text="Appearance Mode:",
            font=ctk.CTkFont(size=12)
        )
        self.theme_label.grid(row=0, column=0, padx=5, pady=(0, 5), sticky="w")

        self.appearance_optionmenu = ctk.CTkOptionMenu(
            buttons_frame,
            values=["System", "Light", "Dark"],
            command=self.change_appearance_mode_event,
            width=180
        )
        self.appearance_optionmenu.grid(row=1, column=0, padx=5, pady=(0, 15), sticky="w")
        self.appearance_optionmenu.set("System")

        self.timestamp_button = ctk.CTkButton(
            buttons_frame,
            text="Toggle Timestamps",
            command=self.toggle_timestamps,
            height=35,
            width=180,
            font=ctk.CTkFont(size=12)
        )
        self.timestamp_button.grid(row=2, column=0, padx=5, pady=(0, 15), sticky="w")

        self.clear_button = ctk.CTkButton(
            buttons_frame,
            text="Clear Console",
            command=self.clear_console,
            height=35,
            width=180,
            font=ctk.CTkFont(size=12)
        )
        self.clear_button.grid(row=3, column=0, padx=5, pady=(0, 15), sticky="w")

        # Logo Row
        logo_frame = ctk.CTkFrame(widgets_container, fg_color="transparent")
        logo_frame.grid(row=1, column=0, sticky="se")

        if self.beko_logo:
            ctk.CTkLabel(
                logo_frame,
                image=self.beko_logo,
                text=""
            ).pack(padx=10, pady=10, side="right")

    def Start_Anom(self):
        """Start anomaly detection"""
        try:
            if self.anom_running:
                self.app1_status_label.configure(
                    text="Already running",
                    text_color="orange"
                )
                return

            self.anom_running = True
            self.anom = Anom.Anomaly(self)
            self.anom_thread = threading.Thread(
                target=self.run_anom_detection,
                daemon=True
            )
            self.anom_thread.start()
            self.app1_status_label.configure(
                text="Detection Running",
                text_color="green"
            )
        except Exception as e:
            self.anom_running = False
            self.app1_status_label.configure(
                text=f"Start error: {str(e)}",
                text_color="red"
            )

    def run_anom_detection(self):
        """Run the anomaly detection"""
        try:
            while self.anom_running:
                self.anom.run_app()
                time.sleep(0.1)
        except Exception as e:
            print(f"Detection error: {e}")
        finally:
            self.anom_running = False

    def Stop_Anom(self):
        """Stop anomaly detection"""
        try:
            if not self.anom_running:
                self.app1_status_label.configure(
                    text="Not running",
                    text_color="red"
                )
                return

            self.anom_running = False
            if self.anom_thread:
                self.anom_thread.join(timeout=2.0)

            if hasattr(self.anom, 'stop'):
                self.anom.stop()

            self.app1_status_label.configure(
                text="Detection Stopped",
                text_color="green"
            )
        except Exception as e:
            self.app1_status_label.configure(
                text=f"Stop error: {str(e)}",
                text_color="red"
            )

    def Start_Shoes(self):
        """Start shoes detection with improved error handling"""
        try:
            if self.shoes_running:
                self.shoes_status_text.configure(
                    text="Already running",
                    text_color="orange"
                )
                return

            # Reset the stop event
            self.stop_shoes_event.clear()
            self.shoes_running = True

            try:
                confidence = float(self.shoes_confidence_var.get())
            except ValueError:
                confidence = 0.5
                self.log_message("Invalid confidence value, using default 0.5", "Warning")

            # Create the shoes detector instance
            try:
                self.shoes_detector = shoes_detection3.StabilizedShoeDetector('model4.pt')
            except Exception as e:
                self.shoes_running = False
                self.shoes_status_text.configure(
                    text=f"Model load error: {str(e)[:30]}...",
                    text_color="red"
                )
                self.log_message(f"Error loading shoes detection model: {str(e)}", "Error")
                return

            # Start the detection in a separate thread
            self.shoes_thread = threading.Thread(
                target=self.run_shoes_detection,
                args=(confidence,),
                daemon=True
            )
            self.shoes_thread.start()

            self.shoes_status_text.configure(
                text="Detection Running",
                text_color="green"
            )
            self.log_message("Safety shoes detection started")

        except Exception as e:
            self.shoes_running = False
            self.shoes_status_text.configure(
                text=f"Start error: {str(e)[:30]}...",
                text_color="red"
            )
            self.log_message(f"Error starting shoes detection: {str(e)}", "Error")

    def run_shoes_detection(self, confidence_threshold):
        """Run the shoes detection with improved cleanup and error handling"""
        cap = None
        window_name = 'Stabilized Safety Shoe Detection'
        consecutive_failures = 0
        max_consecutive_failures = 10

        try:
            # Initialize camera with retry logic
            for attempt in range(3):
                cap = cv2.VideoCapture(0)
                if cap.isOpened():
                    break
                time.sleep(1)  # Wait before retry
                self.log_message(f"Camera initialization attempt {attempt + 1} failed", "Warning")

            if not cap.isOpened():
                self.log_message("Could not open camera after 3 attempts", "Error")
                return

            # Set camera properties
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer size to prevent lag

            # Store reference for cleanup
            self.shoes_cap = cap

            # Create window in a thread-safe way
            self.root.after(0, self.create_shoes_window, window_name)

            frame_count = 0
            last_status_update = time.time()
            fps_counter = []
            prev_time = time.time()
            self.log_message("Shoes detection started successfully", "Info")

            while self.shoes_running and not self.stop_shoes_event.is_set():
                if not cap.isOpened():
                    self.log_message("Camera connection lost", "Error")
                    break

                ret, frame = cap.read()
                if not ret:
                    consecutive_failures += 1
                    if consecutive_failures >= max_consecutive_failures:
                        self.log_message("Too many consecutive camera failures, stopping detection", "Error")
                        break
                    time.sleep(0.1)  # Brief pause before retry
                    continue
                else:
                    consecutive_failures = 0  # Reset failure counter on success

                # Update frame count and FPS
                frame_count += 1
                self.shoes_detector.frame_count = frame_count

                current_time = time.time()
                if prev_time > 0:
                    fps = 1 / (current_time - prev_time) if (current_time - prev_time) > 0 else 0
                    fps_counter.append(fps)
                    if len(fps_counter) > 30:  # Keep last 30 FPS values
                        fps_counter.pop(0)
                prev_time = current_time

                try:
                    # Run detection with tracking
                    results = self.shoes_detector.model.track(
                        frame,
                        verbose=False,
                        conf=confidence_threshold,
                        iou=0.5,
                        max_det=10,
                        persist=True
                    )

                    if results[0].boxes is not None:
                        self.shoes_detector.update_detection_history(results[0].boxes)

                    stable_detections = self.shoes_detector.get_stable_detections(results[0].boxes)

                    # Count different shoe types
                    protective_count = 0
                    normal_count = 0
                    unstable_count = 0
                    unknown_count = 0

                    # Draw detections on frame
                    for det in stable_detections:
                        xmin, ymin, xmax, ymax = det['bbox']
                        classname = det['class']
                        confidence = det['conf']
                        track_id = det['track_id']
                        is_stable = det['is_stable']
                        stability_level = det.get('stability_level', 0)

                        color = self.shoes_detector.get_detection_color(classname)

                        # Adjust color intensity based on stability
                        if is_stable:
                            intensity = 0.7 + (stability_level * 0.3)
                            color = tuple(int(c * intensity) for c in color)
                            color = tuple(min(255, c) for c in color)

                        shoe_type = self.shoes_detector.classify_shoe_type(classname)
                        if shoe_type == 'protective':
                            protective_count += 1
                        elif shoe_type == 'normal':
                            normal_count += 1
                        else:
                            unknown_count += 1

                        if not is_stable:
                            unstable_count += 1

                        # Draw rectangle with thickness based on stability
                        if is_stable:
                            thickness = max(2, int(3 + stability_level * 2))
                        else:
                            thickness = 1

                        cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, thickness)

                        # Draw label
                        label = f"{classname} {confidence:.2f}"
                        if is_stable:
                            label += f" (S:{stability_level:.1f})"

                        cv2.putText(frame, label, (xmin, ymin - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                    # Update status periodically
                    current_time = time.time()
                    if current_time - last_status_update > 0.5:  # Update every 500ms
                        status_text = f"P:{protective_count} N:{normal_count} U:{unknown_count}"
                        if unstable_count > 0:
                            status_text += f" Unstable:{unstable_count}"
                        self.root.after(0, self.update_shoes_status, status_text)
                        last_status_update = current_time

                except Exception as e:
                    self.log_message(f"Detection processing error: {str(e)}", "Error")
                    continue

                # Show frame in a thread-safe way
                self.root.after(0, self.update_shoes_display, window_name, frame)

                # Check for key presses
                key = cv2.waitKey(1) & 0xFF
                if key == 27:  # ESC key
                    self.log_message("Shoes detection stopped by user (ESC key)", "Info")
                    break
                elif key == ord('r') or key == ord('R'):
                    self.shoes_detector.detection_history.clear()
                    self.log_message("Tracking history reset", "Info")
                elif key == ord('p') or key == ord('P'):
                    timestamp = int(time.time())
                    filename = f'stable_detection_{timestamp}_frame_{frame_count}.png'
                    cv2.imwrite(filename, frame)
                    self.log_message(f'Screenshot saved: {filename}', "Info")

                time.sleep(0.01)  # Small delay to prevent excessive CPU usage

        except Exception as e:
            self.log_message(f"Critical error in shoes detection: {str(e)}", "Error")
        finally:
            # Clean shutdown
            self.shoes_running = False
            self.root.after(0, self.cleanup_shoes_detection, cap, window_name)

    def create_shoes_window(self, window_name):
        """Create the shoes detection window in the main thread"""
        try:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, 800, 600)
        except Exception as e:
            self.log_message(f"Error creating window: {str(e)}", "Error")

    def update_shoes_status(self, text):
        """Update the shoes status display (thread-safe)"""
        try:
            if hasattr(self, 'shoes_status_text') and self.shoes_status_text.winfo_exists():
                self.shoes_status_text.configure(text=text, text_color="green")
        except Exception as e:
            # Silently handle widget destruction during shutdown
            pass

    def update_shoes_display(self, window_name, frame):
        """Update the shoes detection display in the main thread"""
        try:
            if self.shoes_running:
                cv2.imshow(window_name, frame)
        except Exception as e:
            self.log_message(f"Display error: {str(e)}", "Error")

    def cleanup_shoes_detection(self, cap, window_name):
        """Clean up shoes detection resources"""
        try:
            # Release camera
            if cap is not None:
                cap.release()

            # Close window safely
            try:
                cv2.destroyWindow(window_name)
                for _ in range(3):
                    cv2.waitKey(1)
            except:
                pass

            # Update status
            self.shoes_status_text.configure(
                text="Detection Stopped",
                text_color="orange"
            )
            self.log_message("Safety shoes detection stopped successfully")
        except Exception as e:
            self.log_message(f"Error during cleanup: {str(e)}", "Error")

    def stop_shoes(self):
        """Stop shoes detection with improved error handling"""
        try:
            if not self.shoes_running:
                self.shoes_status_text.configure(
                    text="Not running",
                    text_color="orange"
                )
                return

            self.log_message("Stopping safety shoes detection...", "Info")
            self.shoes_running = False
            self.stop_shoes_event.set()

            # Wait for thread to finish with timeout
            if self.shoes_thread and self.shoes_thread.is_alive():
                self.shoes_thread.join(timeout=2.0)

            # Update status
            self.shoes_status_text.configure(
                text="Detection Stopped",
                text_color="orange"
            )
        except Exception as e:
            self.log_message(f"Error stopping shoes detection: {str(e)}", "Error")

    def toggle_hand_gesture_recognition(self):
        """Toggle hand gesture recognition on/off"""
        try:
            if not self.hand_gesture_recognition.is_running:
                self.hand_gesture_recognition.start_recognition()
                self.start_btn.configure(text="Hand Gesture Recognition Running")
                self.log_message("Hand gesture recognition started - 30 second timer active")
            else:
                self.hand_gesture_recognition.stop_recognition()
                self.start_btn.configure(text="Start Hand Gesture Recognition")
                self.log_message("Hand gesture recognition stopped")
        except Exception as e:
            self.log_message(f"Error toggling hand gesture recognition: {str(e)}", "Error")

    def stop_hand_gesture_recognition(self):
        """Stop hand gesture recognition"""
        try:
            if self.hand_gesture_recognition.is_running:
                self.hand_gesture_recognition.stop_recognition()
                self.start_btn.configure(text="Start Hand Gesture Recognition")
                self.log_message("Hand gesture recognition stopped")
            else:
                self.log_message("Hand gesture recognition is not running")
        except Exception as e:
            self.log_message(f"Error stopping hand gesture recognition: {str(e)}", "Error")

    def on_close(self):
        """Handle window close event with proper cleanup"""
        try:
            self.log_message("Shutting down application...", "Info")

            # Stop all running processes
            self.Stop_Anom()
            self.stop_shoes()
            self.stop_hand_gesture_recognition()

            # Give threads time to finish
            time.sleep(0.5)

            # Destroy the main window
            self.root.quit()
            self.root.destroy()

        except Exception as e:
            print(f"Error during shutdown: {e}")
            # Force exit if normal shutdown fails
            try:
                self.root.destroy()
            except:
                pass

    def toggle_timestamps(self):
        """Toggle timestamp display"""
        current = self.timestamp_var.get()
        self.timestamp_var.set(not current)
        status = "ON" if not current else "OFF"
        self.log_message(f"Timestamps turned {status}")

    def clear_console(self):
        """Clear console messages"""
        try:
            self.unified_console.delete("1.0", "end")
            self.log_message("Console cleared")
        except Exception as e:
            print(f"Error clearing console: {e}")

    def change_appearance_mode_event(self, new_appearance_mode):
        """Change appearance mode"""
        try:
            ctk.set_appearance_mode(new_appearance_mode)
            self.log_message(f"Changed theme to {new_appearance_mode} mode")
        except Exception as e:
            self.log_message(f"Error changing theme: {str(e)}", "Error")

    def log_message(self, message, source="System"):
        """Log a message to console with error handling"""
        try:
            timestamp = time.strftime("%H:%M:%S") if self.timestamp_var.get() else ""
            log_entry = f"{f'[{timestamp}] ' if timestamp else ''}{source}: {message}\n"

            if hasattr(self, 'unified_console') and self.unified_console.winfo_exists():
                self.unified_console.insert("end", log_entry)
                self.unified_console.see("end")
        except Exception as e:
            # Fallback to console if GUI logging fails
            print(f"Log error: {e} - Message: {message}")

    def update_status(self, message, color="white"):
        """Update the status message display"""
        try:
            if hasattr(self, 'status_label') and self.status_label.winfo_exists():
                self.status_label.configure(text=message, text_color=color)
        except Exception as e:
            print(f"Error updating status: {e}")

    def update_progress(self, value):
        """Update the progress bar"""
        try:
            if hasattr(self, 'progress_bar') and self.progress_bar.winfo_exists():
                self.progress_bar.set(value)
        except Exception as e:
            print(f"Error updating progress: {e}")

    def run(self):
        """Run the application with error handling"""
        try:
            self.log_message("BEKO Hand Gesture Recognition System started")
            self.root.mainloop()
        except Exception as e:
            print(f"Critical error in main loop: {e}")
        finally:
            pass


if __name__ == "__main__":
    try:
        app = GUI()
        app.run()
    except Exception as e:
        print(f"Failed to start application: {e}")