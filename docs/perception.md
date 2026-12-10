# Perception and inference

The five-class segmentation stage uses MobileNetV3-Large with a U-Net-style decoder. The palette represents road, lane marking, undrivable space, the host vehicle and background. Training uses weighted cross-entropy and Dice loss, nearest-neighbor mask resizing and route/dongle-grouped splits. See the [training configuration](../configs/phase01_train.yaml).

The model registry records RT-DETRv2 R18 detection, a ByteTrack-style lifecycle, a SORT-style fallback, and Depth Anything V2 Small. Detection observations retain class, score and validity. Association uses high- and low-confidence passes and stable track state. The depth output is relative and scale-ambiguous. See the [pinned model configuration](../configs/phase02_models.yaml).

The inference backend layer supports reference PyTorch, ONNX Runtime and TensorRT candidates. Promotion is gated per model. The Phase 07 selected profile used TensorRT FP16 segmentation and relative depth with the reference PyTorch detector after accelerated detector candidates missed the empty-scene gate. Depth scheduling carries forward the observation timestamp and stale flag. See the [historical results](results.md) and [backend implementation](../src/inference_backends/).
