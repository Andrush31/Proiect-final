# Hand Gesture Recognition with Timer

This module provides hand gesture recognition functionality with a 30-second timer for OK sign detection. It has been integrated into the main GUI system to replace the face recognition functionality.

## Features

### Timer Functionality
- **30-second countdown timer** for OK sign detection
- **Visual timer display** on the camera window showing remaining time
- **Color-coded timer**: Green (>20s), Yellow (5-20s), Red (<5s)
- **Automatic camera closure** upon successful OK sign detection
- **Timeout warning** if OK sign is not detected within the time limit

### OK Sign Detection
- **Strict OK sign recognition** using MediaPipe and custom classifiers
- **Confirmation period** of 1.5 seconds to ensure stable detection
- **Visual feedback** with green landmarks when authorized
- **Automatic shutdown** when OK sign is successfully detected

### Integration with GUI
- **Seamless integration** with the existing BEKO GUI system
- **Real-time status updates** in the console
- **Start/Stop controls** through the GUI interface
- **Error handling** and logging throughout the system

## How to Use

### Starting the System
1. Run the main GUI: `python GUIv2.py`
2. Click "Start Hand Gesture Recognition" in the main panel
3. The camera will open with a 30-second countdown timer

### During Recognition
1. **Show an OK sign** (👌) to the camera
2. **Hold the gesture** for at least 1.5 seconds for confirmation
3. **Watch the timer** - it will change color as time runs out
4. **Monitor the console** for status updates

### Outcomes
- **Success**: If OK sign is detected within 30 seconds
  - Green "AUTHORIZED" message appears
  - Camera closes automatically
  - Success message logged to console

- **Timeout**: If no OK sign is detected within 30 seconds
  - Red warning message appears on camera window
  - "TIME OUT - OK SIGN NOT DETECTED" displayed
  - User can press ESC to close manually

## Technical Details

### Camera Optimization
The system includes several camera optimizations for better performance:
- **Resolution**: Set to 1280x720 (HD) for better quality
- **FPS**: Set to 30 FPS for smooth operation
- **Buffer size**: Minimized to 1 frame for lower latency
- **Codec**: Uses MJPG for efficient compression
- **Autofocus**: Disabled for faster processing
- **Responsive UI**: Text and UI elements scale automatically with resolution

### Timer Implementation
```python
# Timer variables
self.recognition_start_time = None
self.recognition_timeout = 30.0  # 30 seconds
self.recognition_timed_out = False
self.warning_shown = False
```

### OK Sign Detection Logic
```python
# OK sign detection (hand_sign_id == 3)
if hand_sign_id == 3:  # OK sign detected
    if current_time - last_ok_detection >= ok_confirmation_duration:
        if not ok_sign_confirmed:
            ok_sign_confirmed = True
            authorized = True
            # Stop recognition and close camera
            self.is_running = False
            break
```

### Visual Elements
- **Timer display**: Bottom-left corner with color-coded countdown
- **Authorization message**: Green "AUTHORIZED" overlay when successful
- **Timeout warning**: Red warning message when time expires
- **Hand landmarks**: Green when authorized, normal colors otherwise

## File Structure

```
Modularizare/
├── app2.py                    # Main hand gesture recognition class
├── GUIv2.py                   # Updated GUI with hand gesture integration
├── test_hand_gesture.py       # Test script for functionality
├── README_Hand_Gesture.md     # This documentation
└── model/                     # Pre-trained models
    ├── keypoint_classifier/   # Hand gesture classification models
    └── point_history_classifier/
```

## Dependencies

- **OpenCV** (cv2) - Camera capture and image processing
- **MediaPipe** - Hand landmark detection
- **NumPy** - Numerical operations
- **CustomTkinter** - GUI framework
- **Custom models** - Pre-trained gesture classifiers

## Testing

Run the test script to verify functionality:
```bash
python test_hand_gesture.py
```

This will test:
- Model initialization
- Timer functionality
- Drawing functions
- OK sign detection logic

## Troubleshooting

### Common Issues
1. **Camera not opening**: Check camera permissions and availability
2. **Models not loading**: Ensure all model files are present in the `model/` directory
3. **Timer not working**: Check system time and threading
4. **OK sign not detected**: Ensure good lighting and clear hand gestures

### Error Messages
- **"Could not open camera"**: Camera access issue
- **"Time limit reached"**: 30-second timer expired
- **"OK sign detected!"**: Successful authorization
- **"Error initializing models"**: Model loading problem

## Future Enhancements

Potential improvements for the system:
- **Configurable timer duration** (currently fixed at 30 seconds)
- **Multiple gesture support** beyond OK sign
- **Audio feedback** for timer warnings
- **Gesture training mode** for custom gestures
- **Performance optimization** for faster detection 