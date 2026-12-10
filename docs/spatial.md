# Spatial intelligence

Camera intrinsics and extrinsics map image rays into the vehicle frame. Ground-plane intersection and inverse perspective mapping produce a vehicle-aligned BEV. Calibrated distance estimates carry profile validity, projection uncertainty and range support. The analytical pinhole fixture exercises known geometry. Missing or nominal calibration triggers limited, non-metric visualization.

The fuser combines lane geometry, projected detections and timestamped ego motion. It distinguishes confidently observed space from unknown and occluded space. Ego-mask handling propagates invalid observations. Temporal road memory warps recent evidence using ego motion and retains age and validity, with separate metrics for fresh and reused evidence.

Experimental localization evaluates box-matched 2D positions using alternate contact-point assumptions and noisy odometry smoothing. Reporting includes common matched support, range coverage and signed longitudinal bias. The supplied camera registry contains public analytical and nominal profiles. Dataset-specific profiles are generated locally with the upstream assets described in [Reproducibility](reproducibility.md). See [projection source](../src/geometry/projection.py), [temporal road memory](../src/fusion/temporal_road_memory.py) and [evaluation results](results.md).
