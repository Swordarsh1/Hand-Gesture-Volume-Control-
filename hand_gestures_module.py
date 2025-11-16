import cv2
import mediapipe as mp
import numpy as np

class HandDetector:
    def __init__(self, mode=False, maxHands=2, detectionCon=0.5, trackCon=0.5):
        self.mode = mode
        self.maxHands = maxHands
        self.detectionCon = detectionCon
        self.trackCon = trackCon

        self.mpHands = mp.solutions.hands
        self.hands = self.mpHands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.maxHands,
            min_detection_confidence=self.detectionCon, 
            min_tracking_confidence=self.trackCon
        )

        self.mpDraw = mp.solutions.drawing_utils
    
    def findHands(self , img , Draw = True):
        imgRGB = cv2.cvtColor(img , cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(imgRGB)
        handnum= []
        if self.results.multi_hand_landmarks:
            for handlms in self.results.multi_hand_landmarks:
                if Draw:
                    self.mpDraw.draw_landmarks(img , handlms , self.mpHands.HAND_CONNECTIONS)
                h , w , c = img.shape
                location = []
                for id , cordinates in enumerate(handlms.landmark):
                    ix , iy  = cordinates.x , cordinates.y 
                    xpos , ypos = ix*w , iy*h
                    cv2.putText(img , str(id) , (int(xpos) , int(ypos)) , 1 , 4 , (255 , 0 , 0) , 1)
                    location.append([id ,xpos , ypos])
                handnum.append(location)      

        return img  , handnum
    
def main():
    cap = cv2.VideoCapture(1)

    hands = HandDetector()

    while True:

        ret , frame = cap.read()
        detector = HandDetector()

        if not ret:
            break

        detector.findHands(frame , True)

        cv2.imshow("Your Hands Are Pretty" , frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()