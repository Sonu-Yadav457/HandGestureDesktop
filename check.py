import cv2
import mediapipe as mp
import joblib

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
clf = joblib.load('model.pkl')

names = {0: 'CURSOR MOVE', 1: 'CLICK', 2: 'SCROLL', 3: 'BRIGHTNESS CONTROL', 4: 'SCREENSHOT'}

cap = cv2.VideoCapture(0)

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
        proba = clf.predict_proba([row])[0]   # confidence %

        label = names[gesture]
        conf  = proba[gesture] * 100

        cv2.putText(frame, f"Gesture: {label}", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.putText(frame, f"Confidence: {conf:.1f}%", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        # Show all 3 probabilities
        cv2.putText(frame, f"CursorMove: {proba[0]*100:.1f}%", (10, 140),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(frame, f"Click:      {proba[1]*100:.1f}%", (10, 165),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(frame, f"Scroll:     {proba[2]*100:.1f}%", (10, 190),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(frame, f"Brightness: {proba[3]*100:.1f}%", (10, 215),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(frame, f"Screenshot: {proba[4]*100:.1f}%", (10, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    cv2.imshow("Gesture Check", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()