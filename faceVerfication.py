
import cv2 as cv
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt


# =====================================
# 1. LOAD YUNET FACE DETECTION MODEL
# =====================================

face_detector = cv.FaceDetectorYN.create(
    "models/face_detection_yunet_2023mar.onnx",
    "",
    (320, 320),
    0.5,  # Confidence threshold
    0.3,  # Helps remove duplicate face detections
    5000
)


# =====================================
# 2. LOAD SFACE FACE RECOGNITION MODEL
# =====================================

face_recognizer = cv.FaceRecognizerSF.create(
    "models/face_recognition_sface_2021dec.onnx",
    ""
)


# =====================================
# 3. CREATE IMAGE COMPARISON PAIRS
# =====================================

test_pairs = [
    ("images/eface.jpg", "images/passport1.jpeg", 1),
    ("images/ronaldo1.jpg", "images/ronaldo2.jpeg", 1),
    ("images/ronaldo1.jpg", "images/eface.jpg", 0),
    ("images/eface.jpg", "images/pappy.jpg", 0),
    ("images/nzambe.jpeg", "images/pappy.jpg", 0)
]


# =====================================
# 4. FUNCTION TO COMPARE TWO FACES
# =====================================

def compare_faces(img1, img2):

    # Detect face in first image
    h1, w1 = img1.shape[:2]
    face_detector.setInputSize((w1, h1))
    _, faces1 = face_detector.detect(img1)

    # Detect face in second image
    h2, w2 = img2.shape[:2]
    face_detector.setInputSize((w2, h2))
    _, faces2 = face_detector.detect(img2)

    # Check if faces exist
    if (faces1 is None or len(faces1) == 0 or
            faces2 is None or len(faces2) == 0):
        return None

    # Align and crop faces
    face1 = face_recognizer.alignCrop(img1, faces1[0])
    face2 = face_recognizer.alignCrop(img2, faces2[0])

    # Create face embeddings
    features1 = face_recognizer.feature(face1)
    features2 = face_recognizer.feature(face2)

    # Compare embeddings
    score = face_recognizer.match(
        features1,
        features2,
        cv.FaceRecognizerSF_FR_COSINE
    )

    return float(score)


# =====================================
# 5. COMPARE ALL IMAGE PAIRS
# =====================================

results = []

for image1, image2, label in test_pairs:

    img1 = cv.imread(image1)
    img2 = cv.imread(image2)

    # Check if images loaded successfully
    if img1 is None or img2 is None:
        print("Image not found:", image1, image2)
        continue

    # Compare faces
    score = compare_faces(img1, img2)

    if score is None:
        print("No face detected in:", image1, "or", image2)
        continue

    # Save score and expected label
    results.append((score, label))

    print("Images:", image1, "and", image2)
    print("Similarity score:", score)
    print("Expected label:", label)
    print("----------------------")


# =====================================
# 6. CHECK IF WE HAVE BOTH CLASSES
# =====================================

genuine_count = sum(1 for score, label in results if label == 1)
impostor_count = sum(1 for score, label in results if label == 0)

if genuine_count == 0 or impostor_count == 0:
    print("You need both genuine and impostor comparisons.")
    raise SystemExit


# =====================================
# 7. CALCULATE FAR AND FRR
# =====================================

thresholds = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

for threshold in thresholds:

    false_acceptances = 0
    false_rejections = 0

    total_impostors = 0
    total_genuine = 0

    for score, label in results:

        prediction = 1 if score >= threshold else 0

        if label == 0:

            total_impostors += 1

            if prediction == 1:
                false_acceptances += 1

        else:

            total_genuine += 1

            if prediction == 0:
                false_rejections += 1

    far = (false_acceptances / total_impostors) * 100

    frr = (false_rejections / total_genuine) * 100

    print("Threshold:", threshold)
    print("FAR:", far, "%")
    print("FRR:", frr, "%")
    print("----------------------")


# =====================================
# 8. GENERATE ROC CURVE AND CALCULATE AUC
# =====================================

y_true = [label for score, label in results]
y_scores = [score for score, label in results]

fpr, tpr, roc_thresholds = roc_curve(y_true, y_scores)

roc_auc = auc(fpr, tpr)

print("AUC:", roc_auc)


# =====================================
# 9. DISPLAY ROC CURVE
# =====================================

plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")

plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("Face Verification ROC Curve")

plt.legend()
plt.grid()

plt.show() 

