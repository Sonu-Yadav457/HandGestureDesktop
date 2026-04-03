import cv2
import mediapipe as mp
import csv

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

# YE CHANGE KARO HAR BAAR
label = 3  # 0 = cursor move, 1 = click, 2 = scroll #3 = Brightness Control, #4 = ScreenShot
samples = 400
count = 0

cap = cv2.VideoCapture(0)

with open('gesture_data.csv', 'a', newline='') as f:
    writer = csv.writer(f)

    while count < samples:
        ret, frame = cap.read()
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            row = []
            for lm in hand.landmark:
                row.extend([lm.x, lm.y]) # Append x and y coordinates of each landmark to the row , 42 values for each landmark (x and y)
            row.append(label) # Append the label at the end of the row
            writer.writerow(row) # Write the row to the CSV file
            count += 1
        
        #progress display
        label_names = {0: 'CURSOR MOVE', 1: 'CLICK', 2: 'SCROLL', 3: 'BRIGHTNESS CONTROL', 4: 'SCREENSHOT'}
        cv2.putText(frame, f"Gesture: {label_names[label]}",
                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.putText(frame, f"Samples: {count}/{samples}",
                    (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)

        cv2.imshow("Data Collection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
print(f"Done! {count} samples saved for label {label}.")

