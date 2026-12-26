# Dragon Fruit Stem Disease Segmentation

**RF-DETR Seg Medium · 768 × 768** · [Download weights (137 MB)](https://github.com/jikekei/pitaya-stem-rfdetr-768/releases/download/v1.0.0/pitaya-stem-rfdetr-768.pth) · [Release notes](https://github.com/jikekei/pitaya-stem-rfdetr-768/releases/tag/v1.0.0) · [MIT-NC license](LICENSE)

This checkpoint identifies five disease classes on dragon fruit (pitaya) stems and outlines individual lesions. A shared encoder feeds an image-level stem classifier and an instance segmentation head. The classifier can request a new photo when the image appears unrelated to dragon fruit stems.

## Performance

| Metric | Result | Evaluation scope |
| --- | ---: | --- |
| Image-level label agreement | **93.33%** | 322 of 345 external images across three diseases and healthy stems |
| Disease classification accuracy | **92.40%** | 243 of 263 diseased images in the external set |
| Mean lesion IoU | **70.55%** | 26 development images with reference masks |
| Mean inference latency | **117.5 ms** | NVIDIA GeForce RTX 3060 Laptop GPU, batch size 1 |
| Parameters | 34,193,044 | Includes the stem classifier |

### Per-class results

Classification and segmentation use separate image sets. A dash indicates that the corresponding set has no reference labels for that class.

| Class | Output label | Correct / total | Agreement | Images with masks | Mean IoU |
| --- | --- | ---: | ---: | ---: | ---: |
| Brown stem spot | `Brown_Stem_Spot` | 76 / 77 | 98.70% | 5 | 72.42% |
| Soft rot | `Soft_Rot` | 82 / 94 | 87.23% | 7 | 87.16% |
| Stem canker | `Stem_Canker` | 85 / 92 | 93.48% | — | — |
| Gray blight | `Gray_Blight` | — | — | 14 | 61.58% |
| Anthracnose | `Anthracnose` | — | — | — | — |
| Healthy | `no_detection` | 79 / 82 | 96.34% | — | — |

**Evaluation protocol.** Both evaluations used full images with a stem threshold of 0.50 and a lesion threshold of 0.25. For classification, the highest-scoring disease label was compared with the source folder label. Accepted images with no detections counted as healthy. Rejected images counted as incorrect. For segmentation, we merged predicted masks of the reference class within each image, calculated intersection over union against the merged reference masks, and averaged across images.

**Latency.** After five warm-up runs, we timed 37 decoded images with CUDA synchronization after each prediction. Median latency was 110.7 ms and the 95th percentile was 149.0 ms. Measurements include preprocessing, inference, mask postprocessing and RLE encoding. They exclude model loading, image decoding and disk I/O. The benchmark used PyTorch 2.8.0+cu128 and RF-DETR 1.14.0.

**Limitations.** Near-duplicate screening excluded high-overlap candidates, but different views of the same plant may remain. Some images were used during model development or comparison, and some reference masks were produced with algorithmic assistance. These results do not establish accuracy across all five diseases in independent orchards. Gray blight had the lowest measured mask overlap.

## Quick start

Use Python 3.12. Download [pitaya-stem-rfdetr-768.pth](https://github.com/jikekei/pitaya-stem-rfdetr-768/releases/download/v1.0.0/pitaya-stem-rfdetr-768.pth) into the repository directory. Replace `stem.jpg` with the path to your photo.

```shell
python -m pip install -r requirements.txt
python predict.py stem.jpg --output result.json
```

The script uses CUDA when available. Add `--device cpu` to run on CPU or `--weights PATH` to load the checkpoint from another directory.

### Reading the output

| Status | Meaning |
| --- | --- |
| `retake` | The stem score is below 0.50. Take another photo with the stem clearly visible. |
| `no_detection` | The image passed the stem check, but no lesion reached the detection threshold. |
| `detected` | The detections are sorted by decreasing confidence. |

Each detection contains a `label`, a `score`, a bounding box in `xywh` format (left, top, width and height in pixels), and a COCO RLE `mask`. Coordinates refer to the original image after EXIF orientation correction. Scores rank detections. An empty result does not establish plant health.

## License

The original contributions to the fine-tuned weights, inference example and documentation are available under [MIT-NC](LICENSE). Non-commercial use, modification and redistribution are permitted with the license notice. Commercial use requires separate written permission. Upstream [Roboflow RF-DETR](https://github.com/roboflow/rf-detr) components retain their [Apache 2.0](LICENSE-Apache-2.0) terms. See [NOTICE](NOTICE).
