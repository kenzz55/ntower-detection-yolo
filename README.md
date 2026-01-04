# N Seoul Tower Detector (YOLOv8)

YOLOv8 기반 객체 검출 모델로 입력 이미지에서 남산타워(N Seoul Tower)의 존재 여부와 위치(Bounding Box) 를 검출하는 프로젝트

## Overview
- **Model**: YOLOv8 (single-class detection)
- **Class**: `0: nseoul_tower`
- **Output**: confidence score + bounding box

## Dataset
- 남산타워 이미지 약 140장 + 비(남산타워) 이미지 약 140장
- train/validation = 8:2
- 라벨링 직접 수행

## Performance (Validation)
- Precision: **0.934**
- Recall: **0.85**
- mAP50: **0.928**
- mAP50-95: **0.451**

## Inference Settings (Key Params)
- `conf=0.3` : 미탐/오탐 균형 상 가장 적절하다고 판단
- `imgsz=640` : 기본 입력 해상도(성능/연산량 균형)
- weights: `best.pt` (학습 완료 가중치 로드)

## Usage (Example)
```python
from ultralytics import YOLO

model = YOLO("best.pt")
results = model("input.jpg", conf=0.3, imgsz=640)
```

<img width="646" height="221" alt="image" src="https://github.com/user-attachments/assets/c340db4e-049f-444a-b2d2-8f94e0670171" />

