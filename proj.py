import sys
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

import cv2
from deepface import DeepFace
import pygame

pygame.mixer.init()

faceCascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(1)

if not cap.isOpened():
    cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise IOError("Cannot open webcam")

emotion_translate = {
    'angry': 'Raiva',
    'disgust': 'Nojo',
    'fear': 'Medo',
    'happy': 'Feliz',
    'sad': 'Triste',
    'surprise': 'Surpreso',
    'neutral': 'Neutro',
}

last_emotion = None
emotion_repetition_count = 0
sound_played_for_emotion = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_resized = cv2.resize(frame, (360, 240))
    gray = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)
    # gray_clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8)).apply(gray)
    faces = faceCascade.detectMultiScale(gray, 1.2, 10)



    cv2.imshow('Face Detection', gray)
    for (x, y, w, h) in faces:
        cv2.rectangle(frame_resized, (x, y), (x+w, y+h), (50, 255, 50), 2)

        face_roi = frame_resized[y:y+h, x:x+w]

        try:

            result = DeepFace.analyze(face_roi, actions=['emotion'], enforce_detection=False, detector_backend='mtcnn')
            dominant_emotion = result[0]['dominant_emotion'] if isinstance(result, list) else result['dominant_emotion']

            if dominant_emotion == last_emotion:
                emotion_repetition_count += 1
            else:
                last_emotion = dominant_emotion
                emotion_repetition_count = 1

            translated_emotion = emotion_translate.get(dominant_emotion, dominant_emotion)

            if emotion_repetition_count > 10:
                print(f"Emoção detectada: {translated_emotion} ({emotion_repetition_count} repetições)")
                cv2.putText(
                    frame_resized,
                    translated_emotion,
                    (10, frame_resized.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (75, 255, 75),
                    2,
                    cv2.LINE_AA,
                )

                match translated_emotion:
                    case 'Feliz':
                        if sound_played_for_emotion != 'Feliz' and not pygame.mixer.music.get_busy():
                            pygame.mixer.music.load('resources/feliz2.mp3')
                            pygame.mixer.music.play()
                            sound_played_for_emotion = 'Feliz'
                    case 'Triste':
                        if sound_played_for_emotion != 'Triste' and not pygame.mixer.music.get_busy():
                            pygame.mixer.music.load('resources/triste.mp3')
                            pygame.mixer.music.play()
                            sound_played_for_emotion = 'Triste'
                    case 'Raiva':
                        if sound_played_for_emotion != 'Raiva' and not pygame.mixer.music.get_busy():
                            pygame.mixer.music.load('resources/raiva.mp3')
                            pygame.mixer.music.play()
                            sound_played_for_emotion = 'Raiva'
                    case 'Medo':
                        if sound_played_for_emotion != 'Medo' and not pygame.mixer.music.get_busy():
                            pygame.mixer.music.load('resources/medo.mp3')
                            pygame.mixer.music.play()
                            sound_played_for_emotion = 'Medo'
                    case 'Surpreso':
                        if sound_played_for_emotion != 'Surpreso' and not pygame.mixer.music.get_busy():
                            pygame.mixer.music.load('resources/surpresa.mp3')
                            pygame.mixer.music.play()
                            sound_played_for_emotion = 'Surpreso'
                    case 'Neutro':
                        if sound_played_for_emotion != 'Neutro' and not pygame.mixer.music.get_busy():
                            pygame.mixer.music.load('resources/neutro.mp3')
                            pygame.mixer.music.play()
                            sound_played_for_emotion = 'Neutro'
                    case _:
                        sound_played_for_emotion = None

        except Exception as e:

            print(f"Erro na analise: {e}")

    cv2.imshow('Emotion Detection', frame_resized)

    if cv2.waitKey(1) & 0xFF == ord('x'):
        break

cap.release()
cv2.destroyAllWindows()