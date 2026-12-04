# EyeScope AI — Biological Research Studio
Cloud edition: Python, Gradio, PyTorch, eight-class synthetic classifier, 2D segmentation, inspector and exports. Render builds fresh synthetic weights using prepare_models.py. These are not the previously distributed binary weights. YOLO requires separately trained cellular weights and optional dependencies. No experimental validation. Original desktop application is in the original ZIP, not this cloud adaptation. Use non-sensitive images only.

## Volume Studio 3D
Generate rounded relief from the last 2D detection or segment a grayscale TIFF stack (2–32 slices, max 256×256). Rotate and zoom in Plotly; export OBJ/PLY. Relief height is assumed, not measured. TIFF segmentation uses the synthetic-trained 2D model slice by slice, not a validated volumetric model. Run `python -m unittest test_volume3d`.


## Live detection
Upload, paste, webcam and bounded video processing. The default single-stage grid detector is YOLO-inspired, not official Ultralytics, and is trained only on generated images during build. External images can be processed but accuracy is unvalidated. Official YOLO requires separately supplied trusted weights and optional dependencies. Send the last frame to 2D segmentation then 3D relief. Camera sessions are limited to 60 seconds per stream; video processing to 90 seconds and sampled frames.


## Official YOLO blood microscopy
GitHub Actions trains YOLOv8n using the published BCCD image splits (RBC, WBC, platelets), evaluates the test split and exports ONNX for OpenCV CPU inference on Render. Patient independence is unknown. The workflow publishes weights and metrics on success. The model is not intended for plant cells or diagnosis. Plant experimental datasets remain outstanding. Camera activation opens the webcam panel; the browser still requires explicit permission and its own capture control.
