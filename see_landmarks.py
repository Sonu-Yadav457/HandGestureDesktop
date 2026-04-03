import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands #initialize the hand tracking model
mp_draw = mp.solutions.drawing_utils #initialize the drawing utility to draw the landmarks on the video feed


cap = cv2.VideoCapture(0)
hands = mp_hands.Hands(max_num_hands = 1, min_detection_confidence = 0.7)

while True:
    ret, frame = cap.read() #read the video feed
    frame = cv2.flip(frame, 1) #mirror effect
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) #convert the color space to RGB
    result = hands.process(rgb) #process the RGB image to find hand landmarks

    if result.multi_hand_landmarks: #if hand landmarks are found
        hand = result.multi_hand_landmarks[0] #get the first hand's landmarks

        #Draw all 21 landmarks on the video feed
        mp_draw.draw_landmarks(frame,hand,mp_hands.HAND_CONNECTIONS)

        #print landmark 4 (thumb tip)  and landmark 8 (index finger tip) live
        thumb_tip = hand.landmark[4] #get the coordinates of the thumb tip
        index_finger_tip = hand.landmark[8] #get the coordinates of the index finger tip

        dist = ((thumb_tip.x - index_finger_tip.x) ** 2 + (thumb_tip.y - index_finger_tip.y) ** 2) ** 0.5 #calculate the distance between the thumb tip and index finger tip

        cv2.putText(frame, f"Thumb(4):  x={thumb_tip.x:.2f}  y={thumb_tip.y:.2f}",(10, 40), cv2.    FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.putText(frame, f"Index(8):  x={index_finger_tip.x:.2f}  y={index_finger_tip.y:.2f}",
        (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        cv2.putText(frame, f"Distance:  {dist:.3f}",
        (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 100, 255), 2)

        color = (0,0,255)  if dist < 0.05 else (255,255,255) #change color to red if the distance is less than 0.05, otherwise keep it white

        cv2.imshow("Landmark View",frame) #display the video feed with landmarks and distance information
        if cv2.waitKey(1) & 0xFF == ord('q'): #press 'q' to exit
            break

cap.release() #release the video capture object
cv2.destroyAllWindows() #close all OpenCV windows