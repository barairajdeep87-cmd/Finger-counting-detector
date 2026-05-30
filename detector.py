import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import os
import urllib.request

# Hand skeletal connections for custom drawing
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),      # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),      # Index
    (5, 9), (9, 10), (10, 11), (11, 12),  # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),# Ring
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17)                              # Palm base
]

def main():
    # Model file setup
    model_path = "hand_landmarker.task"
    if not os.path.exists(model_path):
        print("Downloading hand_landmarker.task model...")
        url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        try:
            urllib.request.urlretrieve(url, model_path)
            print("Download complete.")
        except Exception as e:
            print(f"Error downloading model: {e}")
            return

    # Configure Hand Landmarker Options
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.5
    )

    # Initialize webcam capture
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open system camera.")
        return

    # Create the Hand Landmarker instance
    with vision.HandLandmarker.create_from_options(options) as landmarker:
        prev_time = 0
        print("Press 'q' or 'ESC' to exit.")

        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("Ignoring empty camera frame.")
                continue

            # Flip the frame horizontally for a mirror/selfie view
            frame = cv2.flip(frame, 1)
            h, w, c = frame.shape

            # Convert to RGB (MediaPipe expects RGB)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Convert to MediaPipe Image object
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            # Run hand landmark detection
            result = landmarker.detect(mp_image)

            total_fingers = 0
            hand_details = []
            detected_hands_list = []

            # Process detection results
            if result.hand_landmarks:
                for i, (hand_landmarks, handedness_list) in enumerate(zip(result.hand_landmarks, result.handedness)):
                    # Get hand label (Left or Right)
                    hand_label = handedness_list[0].category_name
                    
                    # Draw Skeletal connections (sleek purple lines)
                    for connection in HAND_CONNECTIONS:
                        start_idx, end_idx = connection
                        start_lm = hand_landmarks[start_idx]
                        end_lm = hand_landmarks[end_idx]
                        
                        start_pt = (int(start_lm.x * w), int(start_lm.y * h))
                        end_pt = (int(end_lm.x * w), int(end_lm.y * h))
                        
                        cv2.line(frame, start_pt, end_pt, (255, 0, 255), 2, cv2.LINE_AA)

                    # Draw Landmark joints (glowing cyan filled circles)
                    for lm in hand_landmarks:
                        pt = (int(lm.x * w), int(lm.y * h))
                        cv2.circle(frame, pt, 4, (255, 255, 0), -1)

                    # Finger Counting Logic
                    fingers = []

                    # 1. Thumb Logic
                    # If Hand is visually 'Left' (thumb is on the left side of the hand):
                    #   Open if tip.x < ip.x
                    # If Hand is visually 'Right' (thumb is on the right side of the hand):
                    #   Open if tip.x > ip.x
                    # Note: Since the image is flipped, the handedness classification label from MediaPipe 
                    # corresponds to the hand's appearance on screen.
                    thumb_tip = hand_landmarks[4]
                    thumb_ip = hand_landmarks[3]
                    
                    if hand_label == "Left":
                        if thumb_tip.x < thumb_ip.x:
                            fingers.append(1)
                        else:
                            fingers.append(0)
                    else:  # Right
                        if thumb_tip.x > thumb_ip.x:
                            fingers.append(1)
                        else:
                            fingers.append(0)

                    # 2. Other 4 Fingers (Index, Middle, Ring, Pinky)
                    # Check if the fingertip is above (y is smaller) the PIP joint
                    # Index: Tip (8) vs PIP (6)
                    if hand_landmarks[8].y < hand_landmarks[6].y:
                        fingers.append(1)
                    else:
                        fingers.append(0)

                    # Middle: Tip (12) vs PIP (10)
                    if hand_landmarks[12].y < hand_landmarks[10].y:
                        fingers.append(1)
                    else:
                        fingers.append(0)

                    # Ring: Tip (16) vs PIP (14)
                    if hand_landmarks[16].y < hand_landmarks[14].y:
                        fingers.append(1)
                    else:
                        fingers.append(0)

                    # Pinky: Tip (20) vs PIP (18)
                    if hand_landmarks[20].y < hand_landmarks[18].y:
                        fingers.append(1)
                    else:
                        fingers.append(0)

                    hand_count = sum(fingers)
                    total_fingers += hand_count
                    hand_details.append(f"{hand_label}: {hand_count}")
                    detected_hands_list.append((hand_label, hand_count))

                    # Position text near the wrist (landmark 0)
                    wrist = hand_landmarks[0]
                    wrist_x = int(wrist.x * w)
                    wrist_y = int(wrist.y * h)
                    
                    text_x = max(10, min(wrist_x - 50, w - 150))
                    text_y = max(35, min(wrist_y - 25, h - 10))

                    # Draw text background card for hand label
                    cv2.rectangle(
                        frame,
                        (text_x - 8, text_y - 22),
                        (text_x + 125, text_y + 8),
                        (40, 40, 40),
                        cv2.FILLED
                    )
                    cv2.putText(
                        frame,
                        f"{hand_label}: {hand_count}",
                        (text_x, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 255),
                        2,
                        cv2.LINE_AA
                    )

            # --- Heads-Up Display (HUD) ---
            # Transparent top panel
            hud_overlay = frame.copy()
            cv2.rectangle(hud_overlay, (0, 0), (w, 80), (25, 25, 25), -1)
            cv2.addWeighted(hud_overlay, 0.7, frame, 0.3, 0, frame)

            # Determine display text and color based on detected hands
            left_count = next((c for l, c in detected_hands_list if l == "Left"), None)
            right_count = next((c for l, c in detected_hands_list if l == "Right"), None)

            if left_count is not None and right_count is not None:
                display_text = f"{left_count} (Left) + {right_count} (Right) = {left_count + right_count}"
                text_color = (0, 255, 0)  # Glowing Green
            elif left_count is not None:
                display_text = f"{left_count} (Left Hand)"
                text_color = (0, 255, 255)  # Cyan
            elif right_count is not None:
                display_text = f"{right_count} (Right Hand)"
                text_color = (0, 255, 255)  # Cyan
            else:
                display_text = "Show hands to count fingers"
                text_color = (150, 150, 150)  # Muted Gray

            # Draw equation/status
            cv2.putText(
                frame,
                display_text,
                (25, 52),
                cv2.FONT_HERSHEY_DUPLEX,
                1.1,
                text_color,
                2,
                cv2.LINE_AA
            )

            # Draw individual hand counts
            if hand_details:
                details_str = " | ".join(hand_details)
                cv2.putText(
                    frame,
                    details_str,
                    (w - 280, 48),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (200, 200, 200),
                    1,
                    cv2.LINE_AA
                )

            # Display instruction banner at the bottom
            cv2.rectangle(frame, (10, h - 35), (280, h - 10), (15, 15, 15), cv2.FILLED)
            cv2.putText(
                frame,
                "Press 'q' or 'ESC' to exit",
                (18, h - 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

            # Calculate FPS
            curr_time = time.time()
            fps = int(1 / (curr_time - prev_time)) if prev_time != 0 else 0
            prev_time = curr_time

            cv2.putText(
                frame,
                f"FPS: {fps}",
                (w - 100, h - 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (100, 255, 100),
                1,
                cv2.LINE_AA
            )

            # Display the frame
            cv2.imshow("Hand Motion and Finger Counter", frame)

            # Key controls
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break

    # Cleanup resources
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
