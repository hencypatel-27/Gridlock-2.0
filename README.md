# Automated Traffic Violation Detection and OCR System

## Overview
This project is a computer vision based prototype for automated traffic violation analysis using photographic evidence. It detects traffic violations, extracts vehicle/violation metadata, performs license plate OCR, and generates annotated evidence images and CSV reports.

## Features
- Reads detection results from `detections.json`
- Processes traffic violation images
- Extracts cropped regions for OCR
- Detects and reads license plates using FastALPR
- Assigns OCR confidence scores
- Flags low-confidence results for manual review
- Saves annotated evidence images
- Exports structured CSV violation reports

## Folder Structure
- `backend/ocr_pipeline.py`
- `member1_output/`
- `output/violations.csv`
- `output/evidence_images/`
- `requirements.txt`

## Output Fields
- `image_name`
- `violation_type`
- `detection_confidence`
- `plate_text`
- `ocr_confidence`
- `review_status`
- `timestamp`
- `evidence_image`

## Review Logic
- `ACCEPTED` -> OCR confidence >= 0.65
- `REVIEW` -> OCR confidence < 0.65
- `NOT_DETECTED` -> plate not detected

## How to Run
```powershell
python .\backend\ocr_pipeline.py
```

## Sample Results
The prototype successfully processed 5 test images:
- 1 accepted plate recognition
- 1 low-confidence review case
- 3 not detected cases

## Future Scope
- Support real-time CCTV/video streams
- Improve OCR with better plate-focused crops
- Add more violation classes such as seatbelt, triple riding, and red-light violation
- Build a web dashboard for authorities