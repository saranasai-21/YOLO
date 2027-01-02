# Models

The four model files are stored with Git LFS.

| File | What it does | Source and licence |
|---|---|---|
| `uvh26_rtdetrv2/weights/RT-DETRv2-S/UVH-26-MV-RT-DETRv2-S.pth` | Finds the vehicles | UVH-26 by IISc (`iisc-aim/UVH-26` on Hugging Face), unchanged, Apache 2.0 |
| `vehicle_type_classifier_v2.pt` | Vehicle type by day | ConvNeXt-Tiny, trained for this project |
| `vehicle_type_classifier_night.pt` | Vehicle type by night | ConvNeXt-Tiny, trained for this project |
| `rfdetr_axle_best.pth` | Finds the axles | RF-DETR, trained for this project |
| `rtdetr_repo/` | Code that runs the first model | `lyuwenyu/RT-DETR`, Git submodule, Apache 2.0 |

Training data used: UVH-26 (IISc, CC BY 4.0), truck axle pictures by Marcomini and Cunha (doi:10.5281/zenodo.17128113, CC BY 4.0), and the project's own CCTV recordings. The pictures and videos are not in this repository.
