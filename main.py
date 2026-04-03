import cv2
import mediapipe as mp
import pyautogui
import joblib
import numpy as np
import screen_brightness_control as sbc
import time
import os

pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0.01

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
clf = joblib.load('model.pkl')

screen_w, screen_h = pyautogui.size()
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

smooth_x, smooth_y = 0, 0
smooth = 0.3

click_cooldown      = 0
scroll_cooldown     = 0
screenshot_cooldown = 0
brightness_cooldown = 0

scroll_ref_y     = None
brightness_ref_y = None

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        hand = result.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        row = []
        for lm in hand.landmark:
            row.extend([lm.x, lm.y])

        gesture = clf.predict([row])[0]

        index_finger_tip = hand.landmark[8]
        thumb_tip        = hand.landmark[4]
        wrist            = hand.landmark[0]

        # --- GESTURE 0 : Cursor Move ---
        if gesture == 0:
            tx = np.interp(index_finger_tip.x, [0.1, 0.9], [0, screen_w])
            ty = np.interp(index_finger_tip.y, [0.1, 0.9], [0, screen_h])

            smooth_x = smooth_x + (tx - smooth_x) * smooth
            smooth_y = smooth_y + (ty - smooth_y) * smooth

            pyautogui.moveTo(int(smooth_x), int(smooth_y))
            scroll_ref_y     = None
            brightness_ref_y = None

        # --- GESTURE 1 : Click ---
        elif gesture == 1 and click_cooldown == 0:
            dist = ((thumb_tip.x - index_finger_tip.x) ** 2 +
                    (thumb_tip.y - index_finger_tip.y) ** 2) ** 0.5
            if dist < 0.05:
                pyautogui.click()
                click_cooldown = 30
                cv2.putText(frame, "CLICK", (10, 160),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

        # --- GESTURE 2 : Scroll ---
        elif gesture == 2:
            index_up  = hand.landmark[8].y  < hand.landmark[6].y
            middle_up = hand.landmark[12].y < hand.landmark[10].y

            if index_up and middle_up:
                wrist_y = wrist.y

                if scroll_ref_y is None:
                    scroll_ref_y = wrist_y

                diff = wrist_y - scroll_ref_y

                if scroll_cooldown == 0:
                    if diff < -0.04:
                        pyautogui.scroll(10)
                        scroll_ref_y = wrist_y
                        scroll_cooldown = 8
                        cv2.putText(frame, "SCROLL UP", (10, 200),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 200, 0), 3)
                    elif diff > 0.04:
                        pyautogui.scroll(-10)
                        scroll_ref_y = wrist_y
                        scroll_cooldown = 8
                        cv2.putText(frame, "SCROLL DOWN", (10, 200),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 200, 0), 3)
            else:
                scroll_ref_y = None

        # --- GESTURE 3 : Brightness Control ---
        elif gesture == 3:
            wrist_y = thumb_tip.y

            if brightness_ref_y is None:
                brightness_ref_y = wrist_y

            diff = wrist_y - brightness_ref_y

            if brightness_cooldown == 0:
                if diff < -0.04:        # haath upar = brightness increase
                    current = sbc.get_brightness()[0]
                    new_val = min(100, current + 10)
                    sbc.set_brightness(new_val)
                    brightness_ref_y = wrist_y
                    brightness_cooldown = 10
                    cv2.putText(frame, f"BRIGHTNESS UP: {new_val}%", (10, 200),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

                elif diff > 0.04:       # haath neeche = brightness decrease
                    current = sbc.get_brightness()[0]
                    new_val = max(0, current - 10)
                    sbc.set_brightness(new_val)
                    brightness_ref_y = wrist_y
                    brightness_cooldown = 10
                    cv2.putText(frame, f"BRIGHTNESS DOWN: {new_val}%", (10, 200),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

        # --- GESTURE 4 : Screenshot ---
        elif gesture == 4 and screenshot_cooldown == 0:
            pinky_up = hand.landmark[20].y < hand.landmark[18].y

            if pinky_up:
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                filename  = f"screenshot_{timestamp}.png"
                pyautogui.screenshot(filename)
                screenshot_cooldown = 60    # 2 sec cooldown at 30fps
                cv2.putText(frame, f"SCREENSHOT SAVED!", (10, 200),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
                print(f"Screenshot saved: {filename}")

        # Cooldowns
        if click_cooldown      > 0: click_cooldown      -= 1
        if scroll_cooldown     > 0: scroll_cooldown     -= 1
        if screenshot_cooldown > 0: screenshot_cooldown -= 1
        if brightness_cooldown > 0: brightness_cooldown -= 1

        # Gesture label display
        names  = {0: 'CURSOR MOVE', 1: 'CLICK', 2: 'SCROLL',
                  3: 'BRIGHTNESS',  4: 'SCREENSHOT'}
        colors = {0: (0, 255, 0),   1: (0, 0, 255), 2: (255, 200, 0),
                  3: (0, 255, 255), 4: (255, 0, 255)}
        cv2.putText(frame, names[gesture], (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, colors[gesture], 3)

    cv2.imshow("Hand Gesture Control", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()