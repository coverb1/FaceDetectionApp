import cv2 as cv

# Load YuNet
face_detector = cv.FaceDetectorYN.create(
    "models/face_detection_yunet_2023mar.onnx",
    "",
    (320, 320)
)

# Load SFace
face_recognizer = cv.FaceRecognizerSF.create(
    "models/face_recognition_sface_2021dec.onnx",
    ""
)

# Load ID image
img = cv.imread("images/id_photo.jpg")

# Check image
if img is None:
    print("Image not found!")
else:
    print("Image loaded successfully!")

    # Get image dimensions
    height, width, channels = img.shape

    # Set YuNet input size
    face_detector.setInputSize((width, height))

    # Detect faces
    _, faces = face_detector.detect(img)

    if faces is None:
        print("No face detected!")
    else:
        print("Face detected!")