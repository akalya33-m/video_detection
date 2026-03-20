import cv2
import numpy as np

# ✅ Auto-load cascades (FIXED)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

# Debug check (important)
if face_cascade.empty():
    print("Error loading face cascade")
if eye_cascade.empty():
    print("Error loading eye cascade")

# Counters
closed_frames = 0
total_frames = 0

# Thresholds
EYE_CLOSED_THRESHOLD = 0.25
DROWSY_PERCLOS = 0.4

def eye_score(eye):
    gray = cv2.cvtColor(eye, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    _, thresh = cv2.threshold(blur, 70, 255, cv2.THRESH_BINARY_INV)

    white = np.sum(thresh == 255)
    total = thresh.size

    ratio = white / total
    return ratio


cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    frame_closed = False
    scores = []

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]
        gray_face = gray[y:y+h, x:x+w]

        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        eyes = eye_cascade.detectMultiScale(gray_face, 1.1, 4)

        for (ex, ey, ew, eh) in eyes:
            eye = face[ey:ey+eh, ex:ex+ew]

            score = eye_score(eye)
            scores.append(score)

            if score > EYE_CLOSED_THRESHOLD:
                state = "CLOSED"
                color = (0, 0, 255)
                frame_closed = True
            else:
                state = "OPEN"
                color = (0, 255, 0)

            cv2.rectangle(face, (ex, ey), (ex+ew, ey+eh), color, 2)
            cv2.putText(face, f"{score:.2f}", (ex, ey-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    # Update counters
    if len(scores) > 0:
        total_frames += 1
        if frame_closed:
            closed_frames += 1

    # Compute PERCLOS
    perclos = closed_frames / total_frames if total_frames > 0 else 0

    # Drowsiness decision
    if perclos > DROWSY_PERCLOS:
        status = "DROWSY"
        status_color = (0, 0, 255)
    else:
        status = "ACTIVE"
        status_color = (0, 255, 0)

    avg_score = np.mean(scores) if len(scores) > 0 else 0

    # Display info
    cv2.putText(frame, f"Eye Score: {avg_score:.2f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    cv2.putText(frame, f"PERCLOS: {perclos:.2f}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    cv2.putText(frame, f"Status: {status}", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 3)

    cv2.imshow("Real-Time Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()