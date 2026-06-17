import cv2
import face_recognition
import os
import numpy as np
import pandas as pd
from datetime import datetime

path = "faces"

images = []
classNames = []

for file in os.listdir(path):
    img = cv2.imread(f"{path}/{file}")
    images.append(img)
    classNames.append(os.path.splitext(file)[0])

def findEncodings(images):
    encodeList = []

    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encode = face_recognition.face_encodings(img)[0]
        encodeList.append(encode)

    return encodeList

def markAttendance(name):
    file_name = "Attendance.csv"

    if not os.path.exists(file_name):
        with open(file_name, "w") as f:
            f.write("Name,Time\n")

    with open(file_name, "r+") as f:
        data = f.readlines()
        names = [line.split(',')[0] for line in data]

        if name not in names:
            now = datetime.now()
            time = now.strftime("%H:%M:%S")
            f.writelines(f"\n{name},{time}")

encodeListKnown = findEncodings(images)

print("Encoding Complete")

cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()

    imgS = cv2.resize(img, (0,0), None, 0.25, 0.25)
    imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)

    facesCurFrame = face_recognition.face_locations(imgS)
    encodesCurFrame = face_recognition.face_encodings(imgS, facesCurFrame)

    for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):

        matches = face_recognition.compare_faces(
            encodeListKnown, encodeFace)

        faceDis = face_recognition.face_distance(
            encodeListKnown, encodeFace)

        matchIndex = np.argmin(faceDis)

        if matches[matchIndex]:
            name = classNames[matchIndex].upper()

            y1, x2, y2, x1 = faceLoc
            y1, x2, y2, x1 = y1*4, x2*4, y2*4, x1*4

            cv2.rectangle(img,(x1,y1),(x2,y2),(0,255,0),2)
            cv2.putText(img,name,(x1,y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,(0,255,0),2)

            markAttendance(name)

    cv2.imshow("Attendance System", img)

    if cv2.waitKey(1) == 13:
        break

cap.release()
cv2.destroyAllWindows()