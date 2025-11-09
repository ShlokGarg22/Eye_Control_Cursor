# STEP 6: Wink detection (one-eye blink click) + full screen coverage

import cv2
import mediapipe as mp
import pyautogui

# Initialize mediapipe + pyautogui
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)
screen_w, screen_h = pyautogui.size()

cap = cv2.VideoCapture(0)

# Landmark indices for eyelids
LEFT_EYE_TOP = 159
LEFT_EYE_BOTTOM = 145
RIGHT_EYE_TOP = 386
RIGHT_EYE_BOTTOM = 374

blink_threshold = 0.012
cooldown = 0  # delay after click to prevent double triggers

# Helper function for smoother cursor movement
def smooth_move(prev, new, alpha=0.15):
    return prev + alpha * (new - prev)

# Track previous cursor pos
prev_x, prev_y = 0, 0

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb_frame)
    h, w, _ = frame.shape

    if result.multi_face_landmarks:
        mesh = result.multi_face_landmarks[0].landmark

        # Eye center averaging (both eyes)
        right_eye_x = sum(mesh[i].x for i in range(474, 478)) / 4
        right_eye_y = sum(mesh[i].y for i in range(474, 478)) / 4
        left_eye_x = sum(mesh[i].x for i in range(469, 473)) / 4
        left_eye_y = sum(mesh[i].y for i in range(469, 473)) / 4

        # Combined eye center for cursor control
        center_x = (right_eye_x + left_eye_x) / 2
        center_y = (right_eye_y + left_eye_y) / 2

        # Map to screen coords
        target_x = int(center_x * screen_w)
        target_y = int(center_y * screen_h)

        # Smooth motion
        cur_x = smooth_move(prev_x, target_x)
        cur_y = smooth_move(prev_y, target_y)
        prev_x, prev_y = cur_x, cur_y

        pyautogui.moveTo(cur_x, cur_y, duration=0.01)

        # --- Wink / Blink detection ---
        left_ratio = mesh[LEFT_EYE_TOP].y - mesh[LEFT_EYE_BOTTOM].y
        right_ratio = mesh[RIGHT_EYE_TOP].y - mesh[RIGHT_EYE_BOTTOM].y

        # Both eyes closed = full blink
        both_blink = (left_ratio < blink_threshold and right_ratio < blink_threshold)
        left_wink = (left_ratio < blink_threshold and right_ratio > blink_threshold)
        right_wink = (right_ratio < blink_threshold and left_ratio > blink_threshold)

        if cooldown == 0:
            if left_wink:
                pyautogui.click()
                cooldown = 10
            elif right_wink:
                pyautogui.rightClick()
                cooldown = 10
            elif both_blink:
                pyautogui.doubleClick()
                cooldown = 15  # slightly longer delay

        if cooldown > 0:
            cooldown -= 1

        # Debug: draw eye points
        for i in range(469, 478):
            x = int(mesh[i].x * w)
            y = int(mesh[i].y * h)
            cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)

    cv2.imshow("Eye Gesture Pointer (Wink Control)", frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
