import os
import json
import cv2
import pandas as pd
from datetime import datetime
from fast_alpr import ALPR


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_DIR = os.path.join(BASE_DIR, "member1_output")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
EVIDENCE_DIR = os.path.join(OUTPUT_DIR, "evidence_images")
CSV_PATH = os.path.join(OUTPUT_DIR, "violations.csv")
DETECTIONS_JSON = os.path.join(INPUT_DIR, "detections.json")

OCR_ACCEPT_THRESHOLD = 0.65

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(EVIDENCE_DIR, exist_ok=True)

alpr = ALPR()


def extract_plate_from_crop(crop_bgr):
    try:
        if crop_bgr is None or crop_bgr.size == 0:
            return "NOT_DETECTED", 0.0

        h, w = crop_bgr.shape[:2]
        if h < 20 or w < 40:
            return "NOT_DETECTED", 0.0

        results = alpr.predict(crop_bgr)

        if not results or len(results) == 0:
            return "NOT_DETECTED", 0.0

        first = results[0]
        plate_text = "NOT_DETECTED"
        plate_conf = 0.0

        if hasattr(first, "ocr") and first.ocr is not None:
            if hasattr(first.ocr, "text") and first.ocr.text:
                plate_text = str(first.ocr.text)

            if hasattr(first.ocr, "confidence") and first.ocr.confidence is not None:
                conf = first.ocr.confidence
                if isinstance(conf, (int, float)):
                    plate_conf = float(conf)
                elif isinstance(conf, list) and len(conf) > 0:
                    numeric = [float(x) for x in conf if isinstance(x, (int, float))]
                    if len(numeric) > 0:
                        plate_conf = sum(numeric) / len(numeric)

        return plate_text, plate_conf

    except Exception as e:
        print(f"OCR error: {e}")
        return "NOT_DETECTED", 0.0


def get_review_status(plate_text, plate_conf):
    if plate_text == "NOT_DETECTED":
        return "NOT_DETECTED"
    if plate_conf < OCR_ACCEPT_THRESHOLD:
        return "REVIEW"
    return "ACCEPTED"


def draw_and_save_evidence(image_path, bbox, violation_type, det_conf, plate_text, plate_conf):
    image = cv2.imread(image_path)
    if image is None:
        return None

    x1, y1, x2, y2 = map(int, bbox)
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(image.shape[1], x2)
    y2 = min(image.shape[0], y2)

    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)

    timestamp = datetime.now().strftime("%d-%m-%Y %H:%M")
    label1 = f"{violation_type} | conf={det_conf:.2f}"
    label2 = f"plate={plate_text} | ocr={plate_conf:.2f}"
    label3 = f"time={timestamp}"

    cv2.putText(image, label1, (x1, max(y1 - 35, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    cv2.putText(image, label2, (x1, max(y1 - 15, 40)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 128, 255), 2)
    cv2.putText(image, label3, (x1, min(y2 + 25, image.shape[0] - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    evidence_name = f"evidence_{os.path.basename(image_path)}"
    evidence_path = os.path.join(EVIDENCE_DIR, evidence_name)
    cv2.imwrite(evidence_path, image)

    relative_evidence_path = os.path.relpath(evidence_path, BASE_DIR)
    return relative_evidence_path, timestamp


def main():
    if not os.path.exists(DETECTIONS_JSON):
        print("detections.json not found inside member1_output/")
        return

    with open(DETECTIONS_JSON, "r") as f:
        detections = json.load(f)

    rows = []

    for item in detections:
        image_name = item["image_name"]
        violation_type = item.get("violation_type", "unknown")
        det_conf = float(item.get("confidence", 0.0))
        bbox = item["bbox"]

        image_path = os.path.join(INPUT_DIR, image_name)
        image = cv2.imread(image_path)

        if image is None:
            print(f"Could not read image: {image_name}")
            continue

        x1, y1, x2, y2 = map(int, bbox)
        img_h, img_w = image.shape[:2]

        x1 = max(0, min(x1, img_w - 1))
        y1 = max(0, min(y1, img_h - 1))
        x2 = max(0, min(x2, img_w))
        y2 = max(0, min(y2, img_h))

        if x2 <= x1 or y2 <= y1:
            print(f"Invalid bbox for {image_name}: {[x1, y1, x2, y2]}")
            continue

        crop = image[y1:y2, x1:x2]

        if crop is None or crop.size == 0:
            print(f"Empty crop for {image_name}")
            continue

        plate_text, plate_conf = extract_plate_from_crop(crop)
        review_status = get_review_status(plate_text, plate_conf)

        evidence_info = draw_and_save_evidence(
            image_path, [x1, y1, x2, y2], violation_type, det_conf, plate_text, plate_conf
        )

        if evidence_info is None:
            continue

        evidence_path, timestamp = evidence_info

        rows.append({
            "image_name": image_name,
            "violation_type": violation_type,
            "detection_confidence": round(det_conf, 4),
            "plate_text": plate_text,
            "ocr_confidence": round(float(plate_conf), 4),
            "review_status": review_status,
            "timestamp": timestamp,
            "evidence_image": evidence_path
        })

    df = pd.DataFrame(rows)
    df.to_csv(CSV_PATH, index=False)
    print(f"Saved CSV: {CSV_PATH}")
    print(f"Saved evidence images in: {EVIDENCE_DIR}")


if __name__ == "__main__":
    main()
    