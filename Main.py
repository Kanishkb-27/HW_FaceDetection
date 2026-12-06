import cv2
import tensorflow as tf
import tf_keras
from deepface import DeepFace
face_cascade = cv2.CascadeClassifier(

cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'

)

if face_cascade.empty():

    raise RuntimeError("Could not load haarcascade_frontalface_default.xml")
cap=cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Camera could not be opened!")
    exit()
frame_count = 0
emotions = []
while True:
    ret, frame=cap.read()
    if not ret:
        print("Error: Failed to capture image")
        break
    gray=cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces=face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30,30))
    frame_count += 1
    if frame_count % 5 == 0:
        emotions = []
        for (x, y, w, h) in faces:
            face_roi = frame[y:y+h, x:x+w]
            try:
                result = DeepFace.analyze(
                    img_path=face_roi,
                    actions=['emotion'],
                    detector_backend='skip',
                    enforce_detection=False
                )
                emotion = result[0]['dominant_emotion']
                emotions.append(emotion)
            except Exception as e:
                print("Emotion analysis error:", e)
                emotions.append("Unknown")
    for i, (x, y, w, h) in enumerate(faces):

        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        emotion = emotions[i] if i < len(emotions) else "Analyzing..."

        cv2.putText(
            frame,
            emotion,
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )
    cv2.imshow("Face Detection - press 'q' to quit", frame)
    if cv2.waitKey(1) & 0xFF==ord("q"):
        print("Quitting...")
        break
cap.release()
cv2.destroyAllWindows()