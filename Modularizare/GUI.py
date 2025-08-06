# Import necessary libraries
import customtkinter as ctk  # Modern GUI framework - provides sleek, customizable widgets
import cv2  # OpenCV for computer vision tasks - handles camera input and image processing
import numpy as np  # Numerical operations library - used for array manipulations
import os  # Operating system interfaces - file path operations, directory checks
from deepface import DeepFace  # Face recognition library - AI-powered face analysis
import threading  # For parallel execution - prevents GUI freezing during long operations
import modal  # Custom module for database and face recognition - your backend logic
import Anom
import multiprocessing
from PIL import Image  # Python Imaging Library - image loading and manipulation
import time  # Time-related functions - delays, timestamps, timing operations
import queue  # For thread-safe queues - safe data passing between threads
from concurrent.futures import ThreadPoolExecutor  # For concurrent execution - parallel processing
import logging  # Logging capabilities - error tracking and debugging

class GUI:
    def __init__(self):
        # Add these to your existing __init__
        self.anom = None
        self.anom_thread = None
        self.anom_running = False

        # Initialize database and face recognition components - connects to your backend
        self.database = modal.Database(self)  # Creates database connection object
        self.face_recognition = modal.FaceRecognition(self, self.database)  # Creates face recognition engine

        # Create main application window - the root container for everything
        self.root = ctk.CTk()  # Main window using CustomTkinter (modern styling)
        self.root.title("BEKO Face Recognition System")  # Window title in title bar
        self.root.geometry("1200x800")  # Initial window size: 1200px wide, 800px tall
        self.root.minsize(1100, 700)  # Minimum window size - prevents shrinking too small

        # Configure grid layout weights for 3 equal columns
        # grid_columnconfigure makes columns expandable with equal weight
        self.root.grid_columnconfigure(0, weight=1)  # Left column (Face Recognition)
        self.root.grid_columnconfigure(1, weight=1)  # Middle column (Anomaly Detection)
        self.root.grid_columnconfigure(2, weight=1)  # Right column (Management Tools)
        self.root.grid_rowconfigure(0, weight=1)  # Single row takes full height

        # Initialize variables for application state
        self.is_running = False  # Boolean flag - tracks if recognition is active
        self.cap = None  # Video capture object - will hold camera connection
        self.recognition_thread = None  # Thread object - for background face recognition
        self.beko_logo = None  # Will store the company logo image

        # Load company logo from file
        self.load_beko_logo()

        # Create the three main frame containers
        self.create_main_frames()

        # Create all GUI widgets and content
        self.create_widgets()  # Creates left column (Face Recognition) content
        self.create_app_frame_1()  # Creates middle column (Anomaly Detection) content
        self.create_app_frame_2()  # Creates right column (Management Tools) content

    def load_beko_logo(self):
        """Load and resize the BEKO company logo for display in header"""
        try:
            # Path to logo image file
            logo_path = "bekologo.png"  # Expected to be in same directory as script

            # Check if logo file exists before trying to load
            if os.path.exists(logo_path):
                # Open and process logo image using PIL
                pil_image = Image.open(logo_path)  # Load image file

                # Calculate new dimensions while maintaining aspect ratio
                aspect_ratio = pil_image.width / pil_image.height  # Original width/height ratio
                new_height = 60  # Fixed height for consistent UI sizing
                new_width = int(new_height * aspect_ratio)  # Calculate proportional width

                # Resize logo using high-quality resampling
                pil_image = pil_image.resize((new_width, new_height), Image.Resampling.LANCZOS)

                # Create CTkImage object for CustomTkinter compatibility
                # CTkImage handles both light and dark theme variations
                self.beko_logo = ctk.CTkImage(light_image=pil_image, dark_image=pil_image, size=(new_width, new_height))
            else:
                # Handle missing logo file gracefully
                print("BEKO logo not found. Please ensure 'bekologo.png' is in the same directory.")
                self.beko_logo = None  # No logo will be displayed
        except Exception as e:
            # Handle any errors during logo loading (file corruption, format issues, etc.)
            print(f"Error loading BEKO logo: {e}")
            self.beko_logo = None

    def create_main_frames(self):
        """Create the three main frames for the application with equal dimensions"""

        # Original face recognition frame (LEFT COLUMN)
        self.main_frame = ctk.CTkFrame(self.root)  # Creates a styled container frame
        # Grid positioning: row=0, column=0 (top-left), sticky="nsew" (expands in all directions)
        # Padding: left=20, right=10, top/bottom=20 pixels
        self.main_frame.grid(row=0, column=0, sticky="nsew", padx=(20, 10), pady=20)

        # Configure internal grid layout for main frame
        self.main_frame.grid_columnconfigure(0, weight=1)  # Single column takes full width
        self.main_frame.grid_rowconfigure(1, weight=1)  # Row 1 (control section) is expandable

        # App Frame 1 (MIDDLE COLUMN - Anomaly Detection)
        self.app_frame_1 = ctk.CTkFrame(self.root)  # Second main container
        # Consistent padding on left/right (10px each side)
        self.app_frame_1.grid(row=0, column=1, sticky="nsew", padx=10, pady=20)
        self.app_frame_1.grid_columnconfigure(0, weight=1)  # Single column layout
        self.app_frame_1.grid_rowconfigure(1, weight=1)  # Expandable content area

        # App Frame 2 (RIGHT COLUMN - Management Tools)
        self.app_frame_2 = ctk.CTkFrame(self.root)  # Third main container
        # Padding: left=10, right=20, top/bottom=20 pixels
        self.app_frame_2.grid(row=0, column=2, sticky="nsew", padx=(10, 20), pady=20)
        self.app_frame_2.grid_columnconfigure(0, weight=1)  # Single column layout
        self.app_frame_2.grid_rowconfigure(1, weight=1)  # Expandable content area

    def create_widgets(self):
        """Create and arrange all GUI components for the face recognition system (LEFT COLUMN)"""

        # ============== HEADER SECTION ==============
        # Header Frame with Logo and Title
        header_frame = ctk.CTkFrame(self.main_frame)  # Container for logo and title
        # Positioned at top of main frame, spans full width
        header_frame.grid(row=0, column=0, sticky="ew", padx=20, pady=(20, 15))
        header_frame.grid_columnconfigure(1, weight=1)  # Column 1 (title) expands

        # Display BEKO Logo if successfully loaded
        if self.beko_logo:
            logo_label = ctk.CTkLabel(header_frame, image=self.beko_logo, text="")  # Empty text for image-only label
            # Positioned on left side of header
            logo_label.grid(row=0, column=0, padx=(15, 10), pady=10, sticky="w")

        # Title and Subtitle Frame - transparent background to blend with parent
        title_frame = ctk.CTkFrame(header_frame, fg_color="transparent")
        title_frame.grid(row=0, column=1, sticky="ew", pady=5)  # Takes remaining space
        title_frame.grid_columnconfigure(0, weight=1)  # Center-align content

        # Main title label - large, bold text
        title_label = ctk.CTkLabel(
            title_frame,
            text="Face Recognition",  # Main application title
            font=ctk.CTkFont(size=24, weight="bold")  # Large, bold font
        )
        title_label.grid(row=0, column=0, sticky="ew")  # Full width

        # Subtitle label - smaller, gray text
        subtitle_label = ctk.CTkLabel(
            title_frame,
            text="AI-Powered Recognition",  # Descriptive subtitle
            font=ctk.CTkFont(size=12),  # Smaller font size
            text_color="gray70"  # Gray color for secondary text
        )
        subtitle_label.grid(row=1, column=0, sticky="ew", pady=(2, 0))  # Below title with small gap

        # ============== MAIN CONTROL PANEL ==============
        # Control Panel Frame - MAIN CONTENT AREA
        control_frame = ctk.CTkFrame(self.main_frame)  # Primary content container
        # Positioned below header, takes most of the vertical space
        control_frame.grid(row=1, column=0, sticky="nsew", padx=20, pady=(0, 15))
        control_frame.grid_columnconfigure(0, weight=1)  # Full width for content

        # ============== DATABASE INFO SECTION ==============
        # Database Info Frame - shows database status
        db_info_frame = ctk.CTkFrame(control_frame)
        db_info_frame.grid(row=0, column=0, sticky="ew", padx=20, pady=15)
        db_info_frame.grid_columnconfigure(0, weight=1)  # Center content

        # Database status title
        ctk.CTkLabel(
            db_info_frame,
            text="Database Status",  # Section title
            font=ctk.CTkFont(size=14, weight="bold")  # Medium bold font
        ).grid(row=0, column=0, pady=(15, 5))

        # Current database status display - updates dynamically
        self.db_status_label = ctk.CTkLabel(
            db_info_frame,
            text="Not loaded",  # Initial status
            text_color="orange"  # Orange color indicates not ready
        )
        self.db_status_label.grid(row=1, column=0, pady=(0, 5))

        # Database count display - shows number of loaded persons
        self.db_count_label = ctk.CTkLabel(
            db_info_frame,
            text="0 persons loaded"  # Initial count
        )
        self.db_count_label.grid(row=2, column=0, pady=(0, 15))

        # ============== CONTROL BUTTONS SECTION ==============
        # Control Buttons Frame
        button_frame = ctk.CTkFrame(control_frame)
        button_frame.grid(row=1, column=0, sticky="ew", padx=20, pady=(0, 15))
        button_frame.grid_columnconfigure(0, weight=1)  # Full width buttons

        # Load Database button - initiates database loading
        self.load_db_btn = ctk.CTkButton(
            button_frame,
            text="Load Database",  # Button text
            command=self.database.load_database_async,  # Function called when clicked
            height=50,  # Button height in pixels
            font=ctk.CTkFont(size=14, weight="bold")  # Button text styling
        )
        self.load_db_btn.grid(row=0, column=0, pady=15, padx=20, sticky="ew")  # Full width

        # Start Recognition button - toggles face recognition on/off
        self.start_btn = ctk.CTkButton(
            button_frame,
            text="Start Recognition",  # Button text
            command=self.face_recognition.toggle_recognition,  # Toggle function
            height=50,  # Consistent height
            font=ctk.CTkFont(size=14, weight="bold"),  # Consistent styling
            state="disabled"  # Initially disabled until DB loads
        )
        self.start_btn.grid(row=1, column=0, pady=(0, 15), padx=20, sticky="ew")

        # ============== SETTINGS SECTION ==============
        # Settings Frame - configuration options
        settings_frame = ctk.CTkFrame(control_frame)
        settings_frame.grid(row=2, column=0, sticky="ew", padx=20, pady=(0, 15))
        settings_frame.grid_columnconfigure(0, weight=1)  # Full width

        # Settings section title
        ctk.CTkLabel(
            settings_frame,
            text="Settings",  # Section title
            font=ctk.CTkFont(size=14, weight="bold")  # Bold section header
        ).grid(row=0, column=0, pady=(15, 10))

        # Threshold setting frame - for recognition sensitivity
        threshold_frame = ctk.CTkFrame(settings_frame)
        threshold_frame.grid(row=1, column=0, sticky="ew", padx=15, pady=10)
        threshold_frame.grid_columnconfigure(1, weight=1)  # Entry field expands

        # Threshold label and entry field
        ctk.CTkLabel(threshold_frame, text="Threshold:").grid(row=0, column=0, padx=10, pady=10)
        self.threshold_var = ctk.StringVar(value="0.7")  # Default threshold value (0.7 = 70% confidence)
        self.threshold_entry = ctk.CTkEntry(threshold_frame, textvariable=self.threshold_var, width=80)
        self.threshold_entry.grid(row=0, column=1, padx=10, pady=10, sticky="ew")

        # Appearance mode frame - theme selector
        appearance_frame = ctk.CTkFrame(settings_frame)
        appearance_frame.grid(row=2, column=0, sticky="ew", padx=15, pady=10)
        appearance_frame.grid_columnconfigure(1, weight=1)  # Dropdown expands

        # Appearance mode selector dropdown
        ctk.CTkLabel(appearance_frame, text="Theme:").grid(row=0, column=0, padx=10, pady=10)
        self.appearance_optionmenu = ctk.CTkOptionMenu(
            appearance_frame,
            values=["Dark", "Light", "System"],  # Available themes
            command=self.change_appearance_mode_event  # Function called when selection changes
        )
        self.appearance_optionmenu.grid(row=0, column=1, padx=10, pady=10, sticky="ew")
        self.appearance_optionmenu.set("Dark")  # Set default theme to Dark

        # ============== STATISTICS SECTION ==============
        # Statistics Frame - shows recognition performance data
        stats_frame = ctk.CTkFrame(control_frame)
        stats_frame.grid(row=3, column=0, sticky="ew", padx=20, pady=(0, 15))
        stats_frame.grid_columnconfigure(0, weight=1)  # Full width

        # Statistics section title
        ctk.CTkLabel(
            stats_frame,
            text="Recognition Statistics",  # Section title
            font=ctk.CTkFont(size=14, weight="bold")  # Bold header
        ).grid(row=0, column=0, pady=(15, 10))

        # Statistics display textbox - scrollable text area
        self.stats_text = ctk.CTkTextbox(stats_frame, height=100)  # 100px height
        self.stats_text.grid(row=1, column=0, sticky="ew", padx=20, pady=(0, 15))
        # Insert initial placeholder text
        self.stats_text.insert("0.0", "Recognition statistics will appear here...")

        # ============== STATUS DISPLAY SECTION ==============
        # Status Display Frame - current operation status
        status_frame = ctk.CTkFrame(self.main_frame)
        status_frame.grid(row=2, column=0, sticky="ew", padx=20, pady=(0, 15))
        status_frame.grid_columnconfigure(0, weight=1)  # Full width

        # Status message label - shows current system state
        self.status_label = ctk.CTkLabel(
            status_frame,
            text="Ready to start face recognition",  # Initial status message
            font=ctk.CTkFont(size=12)  # Standard font size
        )
        self.status_label.grid(row=0, column=0, pady=10)

        # Progress bar - shows operation progress
        self.progress_bar = ctk.CTkProgressBar(status_frame)
        self.progress_bar.grid(row=1, column=0, sticky="ew", padx=20, pady=(0, 10))
        self.progress_bar.set(0)  # Initialize to 0% progress

        # ============== FOOTER SECTION ==============
        # Footer Frame - branding and credits
        footer_frame = ctk.CTkFrame(self.main_frame)
        footer_frame.grid(row=3, column=0, sticky="ew", padx=20, pady=(0, 20))
        footer_frame.grid_columnconfigure(0, weight=1)  # Center content

        # Footer branding text
        footer_label = ctk.CTkLabel(
            footer_frame,
            text="Powered by BEKO Technology Solutions",  # Company branding
            font=ctk.CTkFont(size=12),  # Small font
            text_color="gray60"  # Subtle gray color
        )
        footer_label.grid(row=0, column=0, pady=10)

    def create_app_frame_1(self):
        """Create the first additional app frame with buttons for new applications (MIDDLE COLUMN)"""

        # ============== HEADER FOR ANOMALY DETECTION ==============
        # Header for App Frame 1
        header_frame_1 = ctk.CTkFrame(self.app_frame_1)
        header_frame_1.grid(row=0, column=0, sticky="ew", padx=20, pady=(20, 15))
        header_frame_1.grid_columnconfigure(0, weight=1)  # Center content

        # Title for App Frame 1 - main feature name
        title_label_1 = ctk.CTkLabel(
            header_frame_1,
            text="Anomaly Detection",  # Feature title
            font=ctk.CTkFont(size=24, weight="bold")  # Large bold font to match other columns
        )
        title_label_1.grid(row=0, column=0, pady=10)

        # Subtitle for App Frame 1 - feature description
        subtitle_label_1 = ctk.CTkLabel(
            header_frame_1,
            text="Machine learning Tool",  # Descriptive subtitle
            font=ctk.CTkFont(size=12),  # Smaller font
            text_color="gray70"  # Gray color for secondary text
        )
        subtitle_label_1.grid(row=1, column=0, pady=(2, 10))

        # ============== MAIN CONTENT FOR ANOMALY DETECTION ==============
        # Main content frame for App Frame 1 - contains all buttons
        content_frame_1 = ctk.CTkFrame(self.app_frame_1)
        content_frame_1.grid(row=1, column=0, sticky="nsew", padx=20, pady=(0, 15))
        content_frame_1.grid_columnconfigure(0, weight=1)  # Full width buttons

        # App buttons for Frame 1 - anomaly detection controls
        # Start Anomaly Recognition button
        app1_btn1 = ctk.CTkButton(
            content_frame_1,
            text="Start Anomaly Recognition",  # Button label
            command=self.Start_Anom,  # Function to call (note: function name doesn't match button purpose)
            height=50,  # Consistent button height
            font=ctk.CTkFont(size=14, weight="bold")  # Consistent font styling
        )
        app1_btn1.grid(row=0, column=0, pady=15, padx=20, sticky="ew")  # Full width with padding

        # Stop Anomaly Recognition button
        app1_btn2 = ctk.CTkButton(
            content_frame_1,
            text="Stop Anomaly Recognition",  # Button label
            command=self.Stop_Anom,
            # Function to call (note: function name doesn't match button purpose)
            height=50,  # Consistent height
            font=ctk.CTkFont(size=14, weight="bold")  # Consistent styling
        )
        app1_btn2.grid(row=1, column=0, pady=10, padx=20, sticky="ew")

        # ============== STATUS FOR ANOMALY DETECTION ==============
        # Status frame for App Frame 1 - shows current state
        status_frame_1 = ctk.CTkFrame(self.app_frame_1)
        status_frame_1.grid(row=2, column=0, sticky="ew", padx=20, pady=(0, 20))
        status_frame_1.grid_columnconfigure(0, weight=1)  # Center content

        # Status label for App Frame 1 - dynamic status updates
        self.app1_status_label = ctk.CTkLabel(
            status_frame_1,
            text="Security applications ready",  # Initial status
            font=ctk.CTkFont(size=12),  # Standard font
            text_color="gray70"  # Subtle color
        )
        self.app1_status_label.grid(row=0, column=0, pady=10)

    def create_app_frame_2(self):
        """Create the second additional app frame with buttons for new applications (RIGHT COLUMN)"""

        # ============== HEADER FOR MANAGEMENT TOOLS ==============
        # Header for App Frame 2
        header_frame_2 = ctk.CTkFrame(self.app_frame_2)
        header_frame_2.grid(row=0, column=0, sticky="ew", padx=20, pady=(20, 15))
        header_frame_2.grid_columnconfigure(0, weight=1)  # Center content

        # Title for App Frame 2 - main section name
        title_label_2 = ctk.CTkLabel(
            header_frame_2,
            text="Safety shoes Recognition",  # Section title
            font=ctk.CTkFont(size=24, weight="bold")  # Large bold font for consistency
        )
        title_label_2.grid(row=0, column=0, pady=10)

        # Subtitle for App Frame 2 - section description
        subtitle_label_2 = ctk.CTkLabel(
            header_frame_2,
            text="Deep learning recognition",  # Descriptive subtitle
            font=ctk.CTkFont(size=12),  # Smaller font
            text_color="gray70"  # Gray color for secondary text
        )
        subtitle_label_2.grid(row=1, column=0, pady=(2, 10))

        # ============== MAIN CONTENT FOR MANAGEMENT TOOLS ==============
        # Main content frame for App Frame 2 - contains all management buttons
        content_frame_2 = ctk.CTkFrame(self.app_frame_2)
        content_frame_2.grid(row=1, column=0, sticky="nsew", padx=20, pady=(0, 15))
        content_frame_2.grid_columnconfigure(0, weight=1)  # Full width buttons

        # Management tool buttons - each button launches a different management module

        # User Management button - manage system users
        app2_btn1 = ctk.CTkButton(
            content_frame_2,
            text="Start Shoes Detecting",  # Button label
            command=self.launch_user_management,  # Corresponding function
            height=50,  # Consistent height
            font=ctk.CTkFont(size=14, weight="bold")  # Consistent styling
        )
        app2_btn1.grid(row=0, column=0, pady=15, padx=20, sticky="ew")

        # System Configuration button - configure system settings
        app2_btn2 = ctk.CTkButton(
            content_frame_2,
            text="Stop Shoes Detecting",  # Button label
            command=self.launch_system_config,  # Corresponding function
            height=50,  # Consistent height
            font=ctk.CTkFont(size=14, weight="bold")  # Consistent styling
        )
        app2_btn2.grid(row=1, column=0, pady=10, padx=20, sticky="ew")

        # Database Manager button - manage database operations

        # ============== STATUS FOR MANAGEMENT TOOLS ==============
        # Status frame for App Frame 2 - shows current management operation status
        status_frame_2 = ctk.CTkFrame(self.app_frame_2)
        status_frame_2.grid(row=2, column=0, sticky="ew", padx=20, pady=(0, 20))
        status_frame_2.grid_columnconfigure(0, weight=1)  # Center content

        # Status label for App Frame 2 - updates when management tools are launched
        self.app2_status_label = ctk.CTkLabel(
            status_frame_2,
            text="Safety tools ready",  # Initial status message
            font=ctk.CTkFont(size=12),  # Standard font size
            text_color="gray70"  # Subtle gray color
        )
        self.app2_status_label.grid(row=0, column=0, pady=10)

    # ============== BUTTON COMMAND METHODS FOR APP FRAME 1 (ANOMALY DETECTION) ==============
    # These methods are called when buttons in the middle column are clicked

    def Start_Anom(self):
        """Start the anomaly detection thread"""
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
        """The thread target function"""
        try:
            while self.anom_running:
                self.anom.run_app()
                time.sleep(0.1)  # Small delay to prevent CPU overload
        except Exception as e:
            print(f"Detection error: {e}")
        finally:
            self.anom_running = False

    def Stop_Anom(self):
        """Stop the anomaly detection"""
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

    def on_close(self):
        """Window close handler"""
        self.Stop_Anom()
        self.root.destroy()


    def launch_time_attendance(self):
        """Launch Time & Attendance System - placeholder method for future button"""
        self.app1_status_label.configure(text="Launching Time & Attendance...", text_color="blue")
        print("Time & Attendance System launched")
        self.anom = Anom.Anomaly(self)

    def launch_security_monitoring(self):
        """Launch Security Monitoring System - placeholder method for future button"""
        self.app1_status_label.configure(text="Launching Security Monitoring...", text_color="blue")
        print("Security Monitoring System launched")


    def launch_event_logging(self):
        """Launch Event Logging System - placeholder method for future button"""
        self.app1_status_label.configure(text="Launching Event Logging...", text_color="blue")
        print("Event Logging System launched")


    def launch_backup_manager(self):
        """Launch Backup Manager - placeholder method for future button"""
        self.app1_status_label.configure(text="Launching Backup Manager...", text_color="blue")
        print("Backup Manager launched")


    # ============== BUTTON COMMAND METHODS FOR APP FRAME 2 (MANAGEMENT TOOLS) ==============
    # These methods are called when buttons in the right column are clicked

    def launch_user_management(self):
        """Launch User Management System - manages system users and permissions"""
        # Update status to green color to differentiate from anomaly detection (blue)
        self.app2_status_label.configure(text="Launching User Management...", text_color="green")
        print("User Management System launched")  # Console debugging output


    def launch_system_config(self):
        """Launch System Configuration - configures system-wide settings"""
        self.app2_status_label.configure(text="Launching System Configuration...", text_color="green")
        print("System Configuration launched")




    # ============== UTILITY METHODS ==============
    # These methods provide additional functionality for the GUI

    def change_appearance_mode_event(self, new_appearance_mode: str):
        """Handle theme change events - called when user selects different theme"""
        # new_appearance_mode will



    def run(self):
        """Start the main application loop"""
        self.root.mainloop()

    def update_status(self, message, color="white"):
        """Update the status message display"""
        self.status_label.configure(text=message, text_color=color)

    def update_progress(self, value):
        """Update the progress bar"""
        self.progress_bar.set(value)


if __name__ == "__main__":
    # Create and run the application
    app = GUI()
    app.run()