# EyeScope AI — Biological Research Studio
Cloud edition: Python, Gradio, PyTorch, eight-class synthetic classifier, 2D segmentation, inspector and exports. Render builds fresh synthetic weights using prepare_models.py. These are not the previously distributed binary weights. YOLO requires separately trained cellular weights and optional dependencies. No experimental validation. Original desktop application is in the original ZIP, not this cloud adaptation. Use non-sensitive images only.

## Volume Studio 3D
Generate rounded relief from the last 2D detection or segment a grayscale TIFF stack (2–32 slices, max 256×256). Rotate and zoom in Plotly; export OBJ/PLY. Relief height is assumed, not measured. TIFF segmentation uses the synthetic-trained 2D model slice by slice, not a validated volumetric model. Run `python -m unittest test_volume3d`.
