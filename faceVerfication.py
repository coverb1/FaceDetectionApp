
import cv2 as cv

# Load YuNet
face_detector = cv.FaceDetectorYN.create(
    "models/face_detection_yunet_2023mar.onnx",
    "",
    (320, 320),
    0.5, #Confidence threshold
    0.3, #Helps remove duplicate face detections
    5000
)

# Load SFace
face_recognizer = cv.FaceRecognizerSF.create(
    "models/face_recognition_sface_2021dec.onnx",
    ""
)

# Load two images
img1 = cv.imread("images/eface.jpg")
img2 = cv.imread("images/passport1.jpeg")

# Check images
if img1 is None or img2 is None:
    print("Image not found!")

else:
    print("Both images loaded successfully!")

    # Detect face in first image
    height1, width1 = img1.shape[:2]
    face_detector.setInputSize((width1, height1))
    _, faces1 = face_detector.detect(img1)

    # Detect face in second image
    height2, width2 = img2.shape[:2]
    face_detector.setInputSize((width2, height2))
    _, faces2 = face_detector.detect(img2)

    # Check if faces were detected
    if faces1  is None:
        print("No face detected in pocho.jpeg!")

    else:
        print("Face detected in pocho.jpeg!")

    if faces2  is None:
        print("No face detected in passport1.jpeg")
    else:
        print("Face detected in passport1.jpeg")

    if faces1 is not None:
        print("Number of faces in first image:",len(faces1))
    if faces2 is not None:
        print("Number of faces in second image",len(faces2))

    for face in faces1:
        print("face detected")

        # Align and crop both faces
        face1 = face_recognizer.alignCrop(img1, faces1[0])
        face2 = face_recognizer.alignCrop(img2, faces2[0])

        # Create embeddings
        features1 = face_recognizer.feature(face1)
        features2 = face_recognizer.feature(face2)

        print("Both face embeddings created!")

        # Compare embeddings
        score = face_recognizer.match(
            features1,
            features2,
            cv.FaceRecognizerSF_FR_COSINE
        )

        print("Similarity score:", score)

        # Display aligned faces
        cv.imshow("First Face", face1)
        cv.imshow("Second Face", face2)

        cv.waitKey(0)
        cv.destroyAllWindows()
