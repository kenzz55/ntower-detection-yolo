import argparse

import cv2
import sys
from ultralytics import YOLO
import numpy as np
import torch


def parse_args():
    p = argparse.ArgumentParser("CV assignment runner")


    p.add_argument("--input", required=True, type=str, help="path to input image")
    p.add_argument("--task", required=True, type=str, choices=["presence", "bbox"])

    return p.parse_args()

def main():
    # Example code
    args = parse_args()
    img = cv2.imread(args.input)


    model = YOLO("best.pt")

    results = model(img, conf=0.3, verbose=False)
    boxes = results[0].boxes

    has_object = boxes is not None and len(boxes) > 0


    if args.task == "presence":
        if has_object:
            print("true")
        else:
            print("false")
        return 0


    if args.task == "bbox":
        if not has_object:
            print("none")
            return 0

        # 가장 confidence 높은 박스 사용
        idx = int(torch.argmax(boxes.conf))
        x1, y1, x2, y2 = boxes.xyxy[idx].cpu().numpy()

        x = int(round(x1))
        y = int(round(y1))
        w = int(round(x2 - x1))
        h = int(round(y2 - y1))


        print(f"{x},{y},{w},{h}")
        return 0

if __name__ == "__main__":
    sys.exit(main())
