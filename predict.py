"""Run the pitaya stem classifier and instance segmenter on a photo."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from pycocotools import mask as masks
from rfdetr import RFDETRSegMedium
from torch.nn import functional as F


class PitayaSegmenter:
    def __init__(self, weights, device):
        self.rf = RFDETRSegMedium.from_checkpoint(str(weights), device=device)
        self.encoder = self.rf.model.model.to(device).eval().backbone[0].encoder
        ckpt = torch.load(weights, map_location="cpu", weights_only=True)
        self.threshold = ckpt["threshold"]
        state = ckpt["subject"]
        self.head = torch.nn.Linear(state["weight"].shape[1], 1).to(device)
        self.head.load_state_dict(state)
        self.head.eval()

    @torch.no_grad()
    def predict(self, image, threshold=0.25):
        scores = []

        def classify(module, inputs, features):
            pooled = [F.normalize(x.float().mean((2, 3)), dim=1) for x in features]
            scores.append(self.head(torch.cat(pooled, dim=1)).sigmoid().item())

        hook = self.encoder.register_forward_hook(classify)
        try:
            result = self.rf.predict(image, threshold=threshold, include_source_image=False)
        finally:
            hook.remove()
        score, = scores
        detections = []
        output = dict(subject_score=score, status="retake", width=image.width,
                      height=image.height, detections=detections)
        if score < self.threshold:
            return output

        for label, conf, mask in zip(result.class_id, result.confidence, result.mask):
            if not 0 <= label < 5 or not mask.any():
                continue
            rle = masks.encode(np.asfortranarray(mask, dtype=np.uint8))
            box = masks.toBbox(rle).tolist()
            rle["counts"] = rle["counts"].decode("ascii")
            detections.append(dict(label=self.rf.class_names[int(label)],
                                   score=float(conf), xywh=box, mask=rle))
        detections.sort(key=lambda x: -x["score"])
        output["status"] = "detected" if detections else "no_detection"
        return output


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("image", type=Path)
    cli.add_argument("--weights", type=Path, default=Path("pitaya-stem-rfdetr-768.pth"))
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cli.add_argument("--output", type=Path, default=Path("result.json"))
    args = cli.parse_args()
    model = PitayaSegmenter(args.weights, args.device)
    with Image.open(args.image) as photo:
        image = ImageOps.exif_transpose(photo).convert("RGB")
    result = model.predict(image)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result["status"], len(result["detections"]), args.output)


if __name__ == "__main__":
    main()
