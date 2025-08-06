import cv2
import threading
import time
import queue
from collections import deque
import numpy as np

class OptimizedMobileCamera:
    def __init__(self, camera_url="http://192.168.165.147:8025/video", 
                 max_fps=30, buffer_size=5, skip_frames=0):
        """
        Optimized camera class with performance improvements
        
        Args:
            camera_url: URL or device index for camera
            max_fps: Maximum target FPS
            buffer_size: Size of frame buffer
            skip_frames: Number of frames to skip for processing
        """
        self.camera_url = camera_url
        self.max_fps = max_fps
        self.buffer_size = buffer_size
        self.skip_frames = skip_frames
        
        # Threading and control
        self.is_running = False
        self.capture_thread = None
        self.display_thread = None
        self.stop_event = threading.Event()
        
        # Frame buffers
        self.frame_queue = queue.Queue(maxsize=buffer_size)
        self.latest_frame = None
        self.frame_count = 0
        
        # Performance monitoring
        self.fps_counter = deque(maxlen=30)
        self.last_fps_time = time.time()
        self.current_fps = 0
        
        # Camera object
        self.cap = None
        
        # Window settings
        self.window_name = 'Optimized Mobile Camera'
        
    def initialize_camera(self):
        """Initialize camera with optimizations"""
        try:
            self.cap = cv2.VideoCapture(self.camera_url)
            
            if not self.cap.isOpened():
                raise Exception(f"Could not open camera at {self.camera_url}")
            
            # Set camera properties for optimal performance
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self.cap.set(cv2.CAP_PROP_FPS, self.max_fps)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize buffer for lower latency
            
            # Use hardware acceleration if available
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            
            # Disable autofocus for faster processing
            self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
            
            # Set exposure to auto for better performance
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            
            print(f"Camera initialized successfully at {self.camera_url}")
            return True
            
        except Exception as e:
            print(f"Error initializing camera: {str(e)}")
            return False
    
    def capture_frames(self):
        """Thread function for capturing frames"""
        frame_interval = 1.0 / self.max_fps
        last_capture_time = time.time()
        
        while not self.stop_event.is_set():
            try:
                current_time = time.time()
                
                # Control capture rate
                if current_time - last_capture_time < frame_interval:
                    time.sleep(0.001)  # Small sleep to prevent busy waiting
                    continue
                
                ret, frame = self.cap.read()
                if not ret:
                    print("Failed to read frame from camera")
                    time.sleep(0.1)
                    continue
                
                # Skip frames for processing optimization
                self.frame_count += 1
                if self.frame_count % (self.skip_frames + 1) != 0:
                    continue
                
                # Update FPS counter
                self.fps_counter.append(current_time)
                if len(self.fps_counter) >= 30:
                    self.current_fps = len(self.fps_counter) / (current_time - self.fps_counter[0])
                
                # Add frame to queue (non-blocking)
                try:
                    if not self.frame_queue.full():
                        self.frame_queue.put_nowait(frame)
                    else:
                        # Remove oldest frame if queue is full
                        try:
                            self.frame_queue.get_nowait()
                        except queue.Empty:
                            pass
                        self.frame_queue.put_nowait(frame)
                except queue.Full:
                    pass
                
                # Update latest frame
                self.latest_frame = frame
                last_capture_time = current_time
                
            except Exception as e:
                print(f"Error in capture thread: {str(e)}")
                time.sleep(0.1)
    
    def display_frames(self):
        """Thread function for displaying frames"""
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, 1280, 720)
        
        last_display_time = time.time()
        display_interval = 1.0 / self.max_fps
        
        while not self.stop_event.is_set():
            try:
                current_time = time.time()
                
                # Control display rate
                if current_time - last_display_time < display_interval:
                    time.sleep(0.001)
                    continue
                
                # Get frame from queue
                try:
                    frame = self.frame_queue.get_nowait()
                except queue.Empty:
                    # Use latest frame if queue is empty
                    frame = self.latest_frame
                
                if frame is not None:
                    # Add FPS display
                    display_frame = self.add_fps_display(frame)
                    
                    # Display frame
                    cv2.imshow(self.window_name, display_frame)
                    last_display_time = current_time
                
                # Check for key press
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:  # 'q' or ESC
                    self.stop_event.set()
                    break
                    
            except Exception as e:
                print(f"Error in display thread: {str(e)}")
                time.sleep(0.1)
    
    def add_fps_display(self, frame):
        """Add FPS counter to frame (only FPS, no frame/queue count)"""
        if frame is None:
            return frame
        display_frame = frame.copy()
        fps_text = f"FPS: {self.current_fps:.1f}"
        cv2.putText(display_frame, fps_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        return display_frame
    
    def start(self):
        """Start camera capture and display"""
        if self.is_running:
            print("Camera is already running")
            return
        
        if not self.initialize_camera():
            return
        
        self.is_running = True
        self.stop_event.clear()
        
        # Start capture thread
        self.capture_thread = threading.Thread(target=self.capture_frames, daemon=True)
        self.capture_thread.start()
        
        # Start display thread
        self.display_thread = threading.Thread(target=self.display_frames, daemon=True)
        self.display_thread.start()
        
        print("Camera started successfully")
        print("Press 'q' or ESC to stop")
    
    def stop(self):
        """Stop camera capture and display"""
        if not self.is_running:
            return
        
        self.is_running = False
        self.stop_event.set()
        
        # Wait for threads to finish
        if self.capture_thread and self.capture_thread.is_alive():
            self.capture_thread.join(timeout=2.0)
        
        if self.display_thread and self.display_thread.is_alive():
            self.display_thread.join(timeout=2.0)
        
        # Release camera
        if self.cap:
            self.cap.release()
            self.cap = None
        
        # Close windows
        cv2.destroyAllWindows()
        
        print("Camera stopped")
    
    def get_video(self, camera_url=None):
        """Legacy method for backward compatibility"""
        if camera_url:
            self.camera_url = camera_url
        
        try:
            self.start()
            
            # Keep running until stopped
            while self.is_running and not self.stop_event.is_set():
                time.sleep(0.1)
                
        except KeyboardInterrupt:
            print("\nStopping camera...")
        finally:
            self.stop()


# Legacy class for backward compatibility
class MobileCamera:
    def __init__(self):
        self.camera = None
        self.optimized_camera = None
    
    def getVideo(self, camera):
        """Legacy method that uses the optimized implementation"""
        self.camera = camera
        self.optimized_camera = OptimizedMobileCamera(camera_url=camera)
        self.optimized_camera.get_video()


# Example usage and testing
if __name__ == "__main__":
    # Test with default camera URL
    camera = OptimizedMobileCamera()
    camera.get_video()