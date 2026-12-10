# Compares two faces using AI embeddings.
import cv2 as cv

# - Loads the face detection AI model.
# - Its job is to find faces in pictures
# Load YuNet face detection model
# YuNet's job is to find where a face is located in an image.
face_detector=cv.FaceDetectorYN.create(
   "models/face_detection_yunet_2023mar.onnx",
    "",
      (320, 320)
)
# Its job is to create face embeddings and compare them.
face_recorganizer=cv.facerecorganizerSF.create(
     "models/face_recognition_sface_2021dec.onnx",
    ""
)
 
print("Both AI models loaded successfully!")