import cv2
import mediapipe as mp
import math
from pycaw.pycaw import AudioUtilities


# -----------------------------
# Windows volume setup
# -----------------------------
devices = AudioUtilities.GetSpeakers()
volume = devices.EndpointVolume

volume_range = volume.GetVolumeRange()
min_volume = volume_range[0]
max_volume = volume_range[1]


# -----------------------------
# MediaPipe hand setup
# -----------------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)


# -----------------------------
# Camera
# -----------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Camera could not be opened.")
    exit()


while True:

    success, frame = cap.read()

    if not success:
        print("ERROR: Could not read camera.")
        break

    # Flip image like a mirror
    frame = cv2.flip(frame, 1)

    # Convert BGR → RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect hands
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            # Thumb tip = landmark 4
            thumb = hand_landmarks.landmark[4]

            # Index finger tip = landmark 8
            index = hand_landmarks.landmark[8]

            height, width, _ = frame.shape

            # Convert normalized coordinates to pixels
            thumb_x = int(thumb.x * width)
            thumb_y = int(thumb.y * height)

            index_x = int(index.x * width)
            index_y = int(index.y * height)

            # Distance between thumb and index finger
            distance = math.hypot(
                index_x - thumb_x,
                index_y - thumb_y
            )

            # -----------------------------
            # Convert finger distance
            # to volume
            # -----------------------------
            MIN_DISTANCE = 25
            MAX_DISTANCE = 200

            distance = max(
                MIN_DISTANCE,
                min(distance, MAX_DISTANCE)
            )

            volume_percent = (
                (distance - MIN_DISTANCE)
                / (MAX_DISTANCE - MIN_DISTANCE)
            ) * 100

            # Convert percentage to Windows volume
            volume_level = (
                min_volume
                + (volume_percent / 100)
                * (max_volume - min_volume)
            )

            volume.SetMasterVolumeLevel(
                volume_level,
                None
            )

            # -----------------------------
            # Draw line between fingers
            # -----------------------------
            cv2.line(
                frame,
                (thumb_x, thumb_y),
                (index_x, index_y),
                (255, 0, 255),
                3
            )

            # Draw finger points
            cv2.circle(
                frame,
                (thumb_x, thumb_y),
                10,
                (0, 255, 0),
                -1
            )

            cv2.circle(
                frame,
                (index_x, index_y),
                10,
                (0, 255, 0),
                -1
            )

            # -----------------------------
            # Display volume
            # -----------------------------
            cv2.putText(
                frame,
                f"Volume: {int(volume_percent)}%",
                (30, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            # -----------------------------
            # Volume bar
            # -----------------------------
            bar_x = 30
            bar_y = 100
            bar_width = 300
            bar_height = 30

            filled_width = int(
                bar_width * volume_percent / 100
            )

            cv2.rectangle(
                frame,
                (bar_x, bar_y),
                (bar_x + bar_width, bar_y + bar_height),
                (255, 255, 255),
                2
            )

            cv2.rectangle(
                frame,
                (bar_x, bar_y),
                (bar_x + filled_width, bar_y + bar_height),
                (0, 255, 0),
                -1
            )

            # Draw hand landmarks
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

    # Instructions
    cv2.putText(
        frame,
        "Stretch fingers = Volume UP",
        (30, 180),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "Shrink fingers = Volume DOWN",
        (30, 215),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "Press Q to quit",
        (30, 250),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # Show camera
    cv2.imshow(
        "Finger Volume Control",
        frame
    )

    # Quit with Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# -----------------------------
# Cleanup
# -----------------------------
cap.release()
cv2.destroyAllWindows()