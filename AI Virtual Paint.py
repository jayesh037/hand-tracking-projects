import cv2
import numpy as np
import time
import os

import HandTrackingModule as htm

brushThickness = 15
eraserThickness = 100
imgCanva = np.zeros((720,1280,3), np.uint8)

folderPath = "Header"
mylist = os.listdir(folderPath)
print(mylist)
overlayList = []
for file in mylist:
    image = cv2.imread(f'{folderPath}/{file}')
    overlayList.append(image)


print(len(overlayList))
header = overlayList[0]
drawColor = (255, 180, 90)


cap = cv2.VideoCapture(0)
cap.set(3,1280)
cap.set(4,720)

detector = htm.handDetector(detectionCon=0.85)
xp,yp = 0,0
while True:
    # 1. Import Image
    success, img = cap.read()
    img = cv2.flip(img, 1)

    # 2. Find Hand Landmarks
    img = detector.findHands(img)
    lmlist = detector.findPosition(img,draw=False)
    if len(lmlist) != 0:
        # print(lmlist)

        #Tip of finger
        x1,y1 = lmlist[8][1:] # index finger
        x2,y2 = lmlist[12][1:] # middle finger

        # 3. Check which fingers are up
        fingers =  detector.fingerUp()
        # print(fingers)

        # 4. Selection Mode - 2 Fingers up
        if fingers[1] == 1 and fingers[2] == 1:
            xp,yp=0,0
            cv2.rectangle(img,(x1,y1-25),(x2,y2+25),drawColor,cv2.FILLED)
            print("Selection Mode")
            #checking for the click
            if y1<125:
                if 250<x1<315:
                    header=overlayList[0]
                    drawColor = (255, 180, 90)
                elif 320<x1<500:
                    header=overlayList[1]
                    drawColor = (120, 200, 120)
                elif 500<x1<625:
                    header=overlayList[2]
                    drawColor = (90, 130, 255)
                elif 625<x1<700:
                    header=overlayList[3]
                    drawColor = (200, 150, 180)
                elif 750<x1<800:
                    header=overlayList[4]
                    drawColor = (60, 160, 255)
                elif 875<x1<1150:
                    header=overlayList[5]
                    drawColor = (180, 105, 255)
                elif 1150<x1<1280:
                    header=overlayList[6]
                    drawColor = (0,0,0)


        # 5. Drawing MOde - 1 Finger up
        if fingers[1] == 1 and fingers[2] == 0:
            cv2.circle(img,(x1,y1),15,drawColor,cv2.FILLED)
            print("Drawing Mode")
            if xp==0 and yp==0:
                xp,yp=x1,y1

            if drawColor == (0,0,0):
                cv2.line(img, (xp, yp), (x1, y1), drawColor, eraserThickness)
                cv2.line(imgCanva, (xp, yp), (x1, y1), drawColor, eraserThickness)

            cv2.line(img, (xp,yp),(x1,y1),drawColor,brushThickness)
            cv2.line(imgCanva, (xp, yp), (x1, y1), drawColor, brushThickness)
            xp,yp=x1,y1

    imgGray = cv2.cvtColor(imgCanva, cv2.COLOR_BGR2GRAY)
    _, imgInv = cv2.threshold(imgGray,50,255,cv2.THRESH_BINARY_INV)
    imgInv = cv2.cvtColor(imgInv, cv2.COLOR_GRAY2BGR)
    img = cv2.bitwise_and(img,imgInv)
    img = cv2.bitwise_or(img, imgCanva)

    #setting header image
    img[0:125, 0:1280]=header
    #img = cv2.addWeighted(img,0.5,imgCanvas,0.5,0)
    cv2.imshow('Image', img)
    cv2.imshow('Canva', imgCanva)
    cv2.waitKey(1)



