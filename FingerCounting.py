import cv2
import time
import os
import HandTrackingModule as htm

wCam,hCam = 1200,720
cap = cv2.VideoCapture(0)
cap.set(3, wCam)
cap.set(4, hCam)

folderPath = r"E:\Projects\Hand Tracking Projects\Fingers"
myList = os.listdir(folderPath)
print(myList)
overlayList = []
for imPath in myList:
    image = cv2.imread(f'{folderPath}/{imPath}')
    print(f'{folderPath}/{imPath}')
    overlayList.append(image)

pTime=0
detector = htm.handDetector(detectionCon=0.8)
tipIds = [4,8,12,16,20]
while True:
    success, img = cap.read()
    img = cv2.flip(img,1)
    img = detector.findHands(img)
    lmList = detector.findPosition(img,draw=False)
    if len(lmList) != 0:
        fingers=[]
        #Thumb
        if lmList[tipIds[0]][1] < lmList[tipIds[0] - 1][1]:
            fingers.append(1)
        else:
            fingers.append(0)
        # 4 FINGERS
        for id in range(1,5):
             if lmList[tipIds[id]][2] < lmList[tipIds[id]-2][2]:
                fingers.append(1)
             else:
                 fingers.append(0)
        # print(fingers)
        totalFingers = fingers.count(1)
        print(totalFingers)

        overlay = overlayList[totalFingers-1]

        oh, ow, oc = overlay.shape
        ih, iw, _ = img.shape

        h = min(oh, ih)
        w = min(ow, iw)

        img[0:h, 0:w] = overlay[0:h, 0:w]

        cv2.rectangle(img, (20, 225), (170, 425), (0, 255, 0), cv2.FILLED)
        cv2.putText(img, str(totalFingers), (45, 375), cv2.FONT_HERSHEY_PLAIN,
                    10, (255, 0, 0), 25)

    currentTime = time.time()
    fps = 1/(currentTime - pTime)
    pTime = currentTime

    cv2.putText(img,f'FPS: {int(fps)}',(400,70),cv2.FONT_HERSHEY_PLAIN,3,(255,0,0),3)

    cv2.imshow('Image', img)
    cv2.waitKey(1)


