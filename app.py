import cv2
import numpy as np
from collections import deque
import mediapipe as mp
import time
import sys
import traceback

# ------------------------------
# Constants and Configuration
# ------------------------------
MODE_DRAW = 0
MODE_ZOOM = 1
MODE_COLOR_CHANGE = 2

# Colors and names (corrected order for BGR format)
COLORS = [
    (0, 0, 255),      # Red (BGR: Blue=0, Green=0, Red=255)
    (0, 255, 0),      # Green (BGR: Blue=0, Green=255, Red=0)
    (255, 0, 0),      # Blue (BGR: Blue=255, Green=0, Red=0)
    (0, 255, 255),    # Yellow (BGR: Blue=0, Green=255, Red=255)
    (255, 255, 0),    # Cyan (BGR: Blue=255, Green=255, Red=0)
    (255, 0, 255)     # Magenta (BGR: Blue=255, Green=0, Red=255)
]
COLOR_NAMES = ["Red", "Green", "Blue", "Yellow", "Cyan", "Magenta"]

# Gesture thresholds
PINCH_THRESHOLD = 0.05  # Normalized distance for pinch gesture
ZOOM_SENSITIVITY = 2.0  # Zoom speed factor
MIN_ZOOM = 1.0
MAX_ZOOM = 5.0

# Animation parameters
COLOR_TRANSITION_DURATION = 0.5  # seconds
CLEAR_FADE_DURATION = 0.8  # seconds
FADE_STEPS = 10  # Number of steps for fade animation

# Stability parameters
MAX_CONSECUTIVE_FRAME_FAILURES = 5  # Max allowed frame read failures before reinitializing
HAND_DETECTION_RESET_INTERVAL = 10.0  # Reset MediaPipe hands every 10 seconds
CAMERA_REINITIALIZE_INTERVAL = 15.0  # Reinitialize camera every 15 seconds

# ------------------------------
# Camera initialization with error handling
# ------------------------------
def initialize_camera():
    print("Initializing camera...")
    for idx in range(3):
        try:
            cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                print(f"Camera found at index {idx}")
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 30)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                ret, test_frame = cap.read()
                if ret:
                    print("Camera initialized successfully")
                    return cap
                else:
                    print(f"Camera at index {idx} opened but failed to capture frame")
                    cap.release()
            else:
                print(f"Failed to open camera at index {idx}")
        except Exception as e:
            print(f"Error initializing camera at index {idx}: {str(e)}")
            traceback.print_exc()
    
    print("Error: Could not find a working camera. Tried indices 0, 1, 2")
    return None

# ------------------------------
# Drawing helper
# ------------------------------
def draw_on_canvas(points, color, thickness=3):
    for stroke in points:
        if len(stroke) < 2:
            continue
        stroke_array = np.array(stroke, dtype=np.int32)
        for i in range(1, len(stroke_array)):
            if stroke_array[i-1] is None or stroke_array[i] is None:
                continue
            cv2.line(paintWindow, tuple(stroke_array[i-1]), tuple(stroke_array[i]), color, thickness)
            cv2.circle(paintWindow, tuple(stroke_array[i]), max(1, thickness//2), color, -1)

# ------------------------------
# Mapping helper (frame -> canvas)
# ------------------------------
def map_to_canvas(hand_x_px, hand_y_px, frame_w, frame_h, canvas_w, canvas_h):
    mapped_x = int(hand_x_px * canvas_w / frame_w)
    mapped_y = int(hand_y_px * canvas_h / frame_h)
    mapped_x = max(0, min(canvas_w-1, mapped_x))
    mapped_y = max(0, min(canvas_h-1, mapped_y))
    return (mapped_x, mapped_y)

# ------------------------------
# Current Color Information Function
# ------------------------------
def get_current_color_info():
    """
    Returns information about the current color being used for drawing.
    
    Returns:
        dict: A dictionary containing:
            - 'bgr': The current BGR values as a tuple (B, G, R)
            - 'rgb': The current RGB values as a tuple (R, G, B) for display
            - 'name': The name of the current color (or transition information)
            - 'hex': The hexadecimal representation of the current color (in RGB order)
            - 'is_transitioning': Boolean indicating if color is transitioning
            - 'from_color': The source color during transition (or None)
            - 'to_color': The target color during transition (or None)
            - 'transition_progress': Progress of transition (0.0 to 1.0)
    """
    global color, color_transition_progress, current_color_index, from_color, to_color
    
    # Current color is in BGR format (B, G, R)
    b, g, r = color
    
    # Convert to RGB for display and hex representation
    rgb_tuple = (r, g, b)
    
    # Convert RGB to hex
    hex_color = f'#{r:02x}{g:02x}{b:02x}'
    
    if color_transition_progress < 1.0:
        # During color transition
        from_name = COLOR_NAMES[(current_color_index - 1) % len(COLOR_NAMES)]
        to_name = COLOR_NAMES[current_color_index]
        color_name = f"{from_name} → {to_name}"
        
        return {
            'bgr': color,
            'rgb': rgb_tuple,
            'name': color_name,
            'hex': hex_color,
            'is_transitioning': True,
            'from_color': from_color,
            'to_color': to_color,
            'transition_progress': color_transition_progress
        }
    else:
        # Not transitioning
        return {
            'bgr': color,
            'rgb': rgb_tuple,
            'name': COLOR_NAMES[current_color_index],
            'hex': hex_color,
            'is_transitioning': False,
            'from_color': None,
            'to_color': None,
            'transition_progress': 1.0
        }

# ------------------------------
# Gesture Detection Helpers
# ------------------------------
def is_palm_open_facing_camera(hand_landmarks):
    """Returns True if the hand shows an open palm facing the camera."""
    try:
        lm = hand_landmarks.landmark
        
        # Finger extended test (index/middle/ring/pinky)
        def finger_up(tip_id, pip_id):
            return lm[tip_id].y < lm[pip_id].y
        
        index_up  = finger_up(8, 6)
        middle_up = finger_up(12, 10)
        ring_up   = finger_up(16, 14)
        pinky_up  = finger_up(20, 18)
        extended_count = sum([index_up, middle_up, ring_up, pinky_up])
        
        if extended_count < 4:
            return False
        
        # Compute palm normal using wrist (0), index_mcp (5), pinky_mcp (17)
        wrist = np.array([lm[0].x, lm[0].y, lm[0].z])
        idx_mcp = np.array([lm[5].x, lm[5].y, lm[5].z])
        pinky_mcp = np.array([lm[17].x, lm[17].y, lm[17].z])
        v1 = idx_mcp - wrist
        v2 = pinky_mcp - wrist
        normal = np.cross(v1, v2)
        norm_len = np.linalg.norm(normal)
        
        if norm_len == 0:
            return False
        normal /= norm_len
        
        # Palm facing camera if normal.z is negative
        return normal[2] < -0.12
    except Exception as e:
        print(f"Error in is_palm_open_facing_camera: {str(e)}")
        return False

def is_pinch_gesture(hand_landmarks):
    """Returns True if thumb and index finger are pinched together."""
    try:
        lm = hand_landmarks.landmark
        thumb_tip = lm[4]
        index_tip = lm[8]
        
        # Calculate normalized distance between thumb and index tips
        distance = np.sqrt((thumb_tip.x - index_tip.x)**2 + 
                           (thumb_tip.y - index_tip.y)**2 + 
                           (thumb_tip.z - index_tip.z)**2)
        
        return distance < PINCH_THRESHOLD
    except Exception as e:
        print(f"Error in is_pinch_gesture: {str(e)}")
        return False

def is_peace_sign(hand_landmarks):
    """Returns True if hand is making a peace sign (index and middle fingers up)."""
    try:
        lm = hand_landmarks.landmark
        
        # Check if index and middle fingers are up
        index_up = lm[8].y < lm[6].y
        middle_up = lm[12].y < lm[10].y
        
        # Check if ring and pinky fingers are down
        ring_down = lm[16].y > lm[14].y
        pinky_down = lm[20].y > lm[18].y
        
        # Check if thumb is down (to avoid conflict with zoom gesture)
        thumb_down = lm[4].y > lm[3].y
        
        return index_up and middle_up and ring_down and pinky_down and thumb_down
    except Exception as e:
        print(f"Error in is_peace_sign: {str(e)}")
        return False

# ------------------------------
# Setup
# ------------------------------
try:
    print("Setting up application...")
    points = [deque(maxlen=1024)]
    point_index = 0
    current_color_index = 0
    color = COLORS[current_color_index]
    paintWindow = np.ones((471, 636, 3), dtype=np.uint8) * 255
    cv2.putText(paintWindow, "Show palm to clear", (420, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)

    cap = initialize_camera()
    if cap is None:
        print("Camera initialization failed. Exiting...")
        sys.exit(1)

    print("Initializing MediaPipe Hands...")
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(max_num_hands=1,
                           min_detection_confidence=0.75,
                           min_tracking_confidence=0.7)
    print("MediaPipe Hands initialized successfully")

    last_point = None
    smoothed_point = None
    alpha = 0.95
    canvas_h, canvas_w = paintWindow.shape[:2]

    # Clear/cooldown variables
    last_clear_time = 0.0
    CLEAR_COOLDOWN = 0.7   # seconds between allowed clears
    clear_msg_end_time = 0.0
    CLEAR_MSG_DURATION = 0.8
    clear_animation_progress = 1.0  # Start at 1.0 (no animation)
    clear_animation_start = 0.0
    is_clearing = False

    # Zoom variables
    zoom_level = 1.0
    pan_center = (canvas_w // 2, canvas_h // 2)
    last_pinch_distance = 0.0
    pinch_start_time = 0.0
    PINCH_COOLDOWN = 0.5  # seconds to stabilize pinch gesture

    # Mode variables
    current_mode = MODE_DRAW
    last_peace_sign_detected = False

    # Color transition variables
    color_transition_start = 0.0
    color_transition_progress = 1.0  # 1.0 means no transition in progress
    from_color = color
    to_color = color

    # Stability tracking variables
    consecutive_frame_failures = 0
    last_frame_time = time.time()
    last_hand_detection_reset = time.time()
    last_camera_reinitialize = time.time()
    drawing_active = False  # Track if drawing was recently active
    last_draw_time = 0.0  # Last time drawing was detected

    print("Setup complete. Starting main loop...")
except Exception as e:
    print(f"Error during setup: {str(e)}")
    traceback.print_exc()
    sys.exit(1)

# ------------------------------
# Main loop
# ------------------------------
frame_count = 0
try:
    while True:
        try:
            current_time = time.time()
            
            # Periodically reinitialize MediaPipe hands to prevent detection issues
            if current_time - last_hand_detection_reset > HAND_DETECTION_RESET_INTERVAL:
                print("Resetting MediaPipe hands detection...")
                hands.close()
                hands = mp_hands.Hands(max_num_hands=1,
                                      min_detection_confidence=0.75,
                                      min_tracking_confidence=0.7)
                last_hand_detection_reset = current_time
            
            # Periodically reinitialize camera to prevent connection issues
            if current_time - last_camera_reinitialize > CAMERA_REINITIALIZE_INTERVAL:
                print("Reinitializing camera...")
                cap.release()
                cap = initialize_camera()
                if cap is None:
                    print("Camera reinitialization failed. Exiting...")
                    break
                last_camera_reinitialize = current_time
                consecutive_frame_failures = 0
            
            ret, frame = cap.read()
            if not ret:
                consecutive_frame_failures += 1
                print(f"Frame capture failed. Consecutive failures: {consecutive_frame_failures}")
                
                if consecutive_frame_failures >= MAX_CONSECUTIVE_FRAME_FAILURES:
                    print("Too many consecutive frame failures. Reinitializing camera...")
                    cap.release()
                    cap = initialize_camera()
                    if cap is None:
                        print("Camera reinitialization failed. Exiting...")
                        break
                    consecutive_frame_failures = 0
                continue
            else:
                consecutive_frame_failures = 0
                
            frame = cv2.flip(frame, 1)
            frame_h, frame_w = frame.shape[:2]
            
            # Handle zoom display
            if current_mode == MODE_ZOOM:
                # Calculate ROI based on zoom level and pan center
                roi_w = int(canvas_w / zoom_level)
                roi_h = int(canvas_h / zoom_level)
                roi_x = max(0, min(pan_center[0] - roi_w // 2, canvas_w - roi_w))
                roi_y = max(0, min(pan_center[1] - roi_h // 2, canvas_h - roi_h))
                
                # Extract ROI and resize to frame dimensions
                roi = paintWindow[roi_y:roi_y+roi_h, roi_x:roi_x+roi_w]
                paint_resized = cv2.resize(roi, (frame_w, frame_h))
            else:
                paint_resized = cv2.resize(paintWindow, (frame_w, frame_h))
            
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)
            
            center_frame = None            # point in frame pixel coords (for cursor on frame)
            center_canvas = None           # point in canvas coords (for drawing stored strokes)
            draw_flag = False
            nib_size = 3
            
            # Handle color transition
            if color_transition_progress < 1.0:
                color_transition_progress = min(1.0, (current_time - color_transition_start) / COLOR_TRANSITION_DURATION)
                # Interpolate between from_color and to_color
                b = int(from_color[0] + (to_color[0] - from_color[0]) * color_transition_progress)
                g = int(from_color[1] + (to_color[1] - from_color[1]) * color_transition_progress)
                r = int(from_color[2] + (to_color[2] - from_color[2]) * color_transition_progress)
                color = (b, g, r)
            else:
                # When transition is complete, ensure color is exactly the target color
                color = to_color
            
            # Handle clear animation
            if clear_animation_progress < 1.0:
                clear_animation_progress = min(1.0, (current_time - clear_animation_start) / CLEAR_FADE_DURATION)
                # Calculate alpha for fade effect
                fade_alpha = clear_animation_progress
                # Create a semi-transparent white overlay
                overlay = np.ones_like(paintWindow, dtype=np.uint8) * 255
                # Blend with the original canvas
                paintWindow = cv2.addWeighted(paintWindow, 1 - fade_alpha, overlay, fade_alpha, 0)
                
                # If animation is complete, reset points
                if clear_animation_progress >= 1.0:
                    points = [deque(maxlen=1024)]
                    point_index = 0
                    cv2.putText(paintWindow, "Show palm to clear", (420, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
                    is_clearing = False
            
            if result.multi_hand_landmarks:
                handLms = result.multi_hand_landmarks[0]
                lm = handLms.landmark
                
                # Instant clear if open palm and cooldown elapsed
                if is_palm_open_facing_camera(handLms) and (current_time - last_clear_time) > CLEAR_COOLDOWN and not is_clearing:
                    # Start clear animation
                    clear_animation_progress = 0.0
                    clear_animation_start = current_time
                    last_clear_time = current_time
                    clear_msg_end_time = current_time + CLEAR_MSG_DURATION
                    is_clearing = True
                
                # Get index fingertip (frame coords)
                index_tip = lm[8]
                x_px = int(index_tip.x * frame_w)
                y_px = int(index_tip.y * frame_h)
                center_frame = np.array([x_px, y_px])
                
                # Compute nib size from index-thumb distance (frame coords)
                thumb_tip = lm[4]
                thumb_x = int(thumb_tip.x * frame_w)
                thumb_y = int(thumb_tip.y * frame_h)
                distance = np.linalg.norm(center_frame - np.array([thumb_x, thumb_y]))
                nib_size = int(np.clip(distance / 2, 2, 15))
                
                # Check for zoom gesture (pinch)
                if is_pinch_gesture(handLms):
                    if current_mode != MODE_ZOOM:
                        # Just entered zoom mode
                        current_mode = MODE_ZOOM
                        pinch_start_time = current_time
                        # Initialize pinch distance
                        last_pinch_distance = np.sqrt(
                            (thumb_tip.x - index_tip.x)**2 + 
                            (thumb_tip.y - index_tip.y)**2
                        )
                    elif current_time - pinch_start_time > PINCH_COOLDOWN:
                        # Calculate current pinch distance
                        curr_pinch_distance = np.sqrt(
                            (thumb_tip.x - index_tip.x)**2 + 
                            (thumb_tip.y - index_tip.y)**2
                        )
                        
                        # Adjust zoom level based on pinch movement
                        if last_pinch_distance > 0:
                            distance_change = (curr_pinch_distance - last_pinch_distance) * ZOOM_SENSITIVITY
                            zoom_level = max(MIN_ZOOM, min(MAX_ZOOM, zoom_level + distance_change))
                        
                        # Update pan center to midpoint between thumb and index
                        mid_x = (thumb_tip.x + index_tip.x) / 2
                        mid_y = (thumb_tip.y + index_tip.y) / 2
                        pan_center = map_to_canvas(mid_x * frame_w, mid_y * frame_h, 
                                                  frame_w, frame_h, canvas_w, canvas_h)
                        
                        last_pinch_distance = curr_pinch_distance
                else:
                    # Check for color change gesture (peace sign)
                    if is_peace_sign(handLms):
                        current_mode = MODE_COLOR_CHANGE
                        if not last_peace_sign_detected and color_transition_progress >= 1.0:
                            # Start color transition
                            from_color = color
                            current_color_index = (current_color_index + 1) % len(COLORS)
                            to_color = COLORS[current_color_index]
                            color_transition_start = current_time
                            color_transition_progress = 0.0
                        last_peace_sign_detected = True
                    else:
                        current_mode = MODE_DRAW
                        last_peace_sign_detected = False
                    
                    # Determine drawing gesture: index up, others down (ignore thumb)
                    def tip_up(tip_id, pip_id): 
                        return lm[tip_id].y < lm[pip_id].y
                        
                    index_up  = tip_up(8, 6)
                    middle_up = tip_up(12, 10)
                    ring_up   = tip_up(16, 14)
                    pinky_up  = tip_up(20, 18)
                    draw_flag = index_up and not middle_up and not ring_up and not pinky_up
                    
                    # Track drawing activity
                    if draw_flag:
                        drawing_active = True
                        last_draw_time = current_time
            else:
                last_point = None
                current_mode = MODE_DRAW
                last_peace_sign_detected = False
                
                # Check if drawing was recently active but now no hand is detected
                if drawing_active and (current_time - last_draw_time) > 1.0:
                    print("Warning: Drawing was active but no hand detected. Possible tracking loss.")
                    drawing_active = False
            
            # Smooth (frame coordinates) for cursor placement
            if center_frame is not None:
                if smoothed_point is None:
                    smoothed_point = center_frame.astype(float)
                else:
                    smoothed_point = alpha * center_frame + (1 - alpha) * smoothed_point
                smoothed_frame_int = (int(smoothed_point[0]), int(smoothed_point[1]))
                
                # Map to canvas coordinates for drawing storage
                center_canvas = map_to_canvas(smoothed_point[0], smoothed_point[1],
                                              frame_w, frame_h, canvas_w, canvas_h)
            else:
                smoothed_frame_int = None
                center_canvas = None
            
            # Drawing logic (use canvas coords for strokes, frame coords for cursor)
            if draw_flag and center_canvas is not None and current_mode == MODE_DRAW and not is_clearing:
                # Cursor on frame (accurate because we use smoothed_frame_int)
                cursor_radius = max(nib_size, 6)
                if smoothed_frame_int is not None:
                    cv2.circle(frame, smoothed_frame_int, cursor_radius, (0, 0, 0), 2)
                    cv2.circle(frame, smoothed_frame_int, nib_size, color, -1)
                
                # Start new stroke if needed
                if last_point is None:
                    points.append(deque(maxlen=1024))
                    point_index += 1
                
                # Add the point (canvas coords)
                points[point_index].appendleft(center_canvas)
                last_point = center_canvas
            elif not draw_flag:
                last_point = None
            
            # Draw accumulated strokes onto paintWindow (only if not clearing)
            if not is_clearing:
                draw_on_canvas(points, color, nib_size)
            
            # If not drawing, show a hover cursor on frame (use frame coords)
            if smoothed_frame_int is not None and not draw_flag:
                cv2.circle(frame, smoothed_frame_int, max(nib_size, 6), (100, 100, 100), 2)
            
            # If recently cleared, show confirmation text on frame
            if current_time < clear_msg_end_time:
                cv2.putText(frame, "Canvas Cleared!", (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
            
            # Display mode and color information
            mode_text = ["Drawing", "Zoom", "Color Change"][current_mode]
            cv2.putText(frame, f"Mode: {mode_text}", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            
            # Get current color information
            color_info = get_current_color_info()
            
            # Show current color name with color swatch
            if color_info['is_transitioning']:
                # During transition, show both colors
                text = f"Color: {color_info['name']}"
            else:
                text = f"Color: {color_info['name']}"
            
            # Draw color swatch
            swatch_size = 20
            swatch_x = 10
            swatch_y = 55
            cv2.rectangle(frame, (swatch_x, swatch_y), (swatch_x + swatch_size, swatch_y + swatch_size), color, -1)
            cv2.rectangle(frame, (swatch_x, swatch_y), (swatch_x + swatch_size, swatch_y + swatch_size), (0, 0, 0), 1)
            
            # Draw text in white for better visibility
            cv2.putText(frame, text, (swatch_x + swatch_size + 10, 60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Add RGB values display (in RGB order for user understanding)
            rgb_text = f"RGB: {color_info['rgb'][0]}, {color_info['rgb'][1]}, {color_info['rgb'][2]}"
            cv2.putText(frame, rgb_text, (swatch_x + swatch_size + 10, 85), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Add hex color display
            hex_text = f"HEX: {color_info['hex']}"
            cv2.putText(frame, hex_text, (swatch_x + swatch_size + 10, 105), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Display zoom level when in zoom mode
            if current_mode == MODE_ZOOM:
                cv2.putText(frame, f"Zoom: {zoom_level:.1f}x", (frame_w - 150, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                # Draw zoom indicator
                indicator_size = int(20 * zoom_level / MAX_ZOOM)
                cv2.circle(frame, (frame_w - 50, 30), indicator_size, (0, 0, 255), 2)
            
            # Overlay and display
            combined = cv2.addWeighted(frame, 0.8, paint_resized, 0.2, 0)
            cv2.imshow("Tracking", combined)
            cv2.imshow("Paint", paintWindow)
            
            # Print frame count and color info every 100 frames
            frame_count += 1
            if frame_count % 100 == 0:
                print(f"Processing frame {frame_count}...")
                print(f"Current color: {color_info['name']}, RGB: {color_info['rgb']}, HEX: {color_info['hex']}")
                if color_info['is_transitioning']:
                    print(f"Transition progress: {color_info['transition_progress']:.2f}")
            
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("User requested to quit")
                break
                
        except Exception as e:
            print(f"Error in main loop: {str(e)}")
            traceback.print_exc()
            # Continue to the next frame instead of crashing
            continue
            
except KeyboardInterrupt:
    print("Keyboard interrupt received. Exiting...")
except Exception as e:
    print(f"Unexpected error: {str(e)}")
    traceback.print_exc()
finally:
    print("Cleaning up resources...")
    if 'cap' in locals() and cap is not None:
        cap.release()
    if 'hands' in locals():
        hands.close()
    cv2.destroyAllWindows()
    print("Application terminated.")