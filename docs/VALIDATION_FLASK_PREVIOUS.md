# v1.1 validation record

- 13 automated unit tests passed, including API transport, input validation, ZIP limits, Grad-CAM response/error handling, and a numerical TensorFlow gradient test with a tiny isolated model.
- Actual TensorFlow 2.22 forward pass and Grad-CAM smoke checks passed on MobileNetV2, EfficientNetB0 and ResNet50 instantiated with untrained weights (spatial map 5×5). This verifies architecture compatibility only, not trained-model accuracy.
- Browser automation passed: full-width shell, five tabs, responsive widths 320/736/1100 px, Grad-CAM panel, disable/enable toggle, stale result reset on model change, 48-image batch with CSV export. The browser used an isolated test double for prediction transport. No browser errors.
- External NASA ZIP passed structurally through the Flask batch API: 48 decoded images, 0 failures, using an isolated test double. No actual classification accuracy has been measured on those images.
- The user's trained .keras exports are not present in this workspace. Real inference on the selected trained checkpoints must be checked after updating the user's working app.
- Internal reporting uses executed experiment run 6d27eefb03d71058. External-result metrics are not included in the website.
