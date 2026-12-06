# KALVETTU Binarisation Studio

A Streamlit-based image preprocessing workbench for experimenting with photographs and scans of ancient Tamil inscriptions.

## Features

- RGB-to-grayscale conversion
- Global histogram equalisation and CLAHE
- Gaussian, median and bilateral denoising
- Otsu, adaptive mean and adaptive Gaussian thresholding
- Morphological opening, closing, erosion and dilation
- Original-versus-processed and processing-stage previews
- Side-by-side comparison of three thresholding methods
- Processed PNG export
- JSON experiment record with source SHA-256, dimensions, OpenCV version, settings and Otsu threshold when applicable

## Requirements

- Python 3.10 or newer recommended
- Windows, macOS or Linux
- Dependencies listed in `requirements.txt`

## Setup and run

### Windows PowerShell

From the repository root:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Virtual-environment activation is not required.

### macOS / Linux

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Streamlit will print a local URL, usually `http://localhost:8501`.

## Suggested experimental workflow

1. Keep the original inscription image unchanged.
2. Upload one image and begin with enhancement, denoising and morphology set to `None`.
3. Compare Otsu, Adaptive Mean and Adaptive Gaussian using the comparison panel.
4. Change one parameter family at a time.
5. Inspect whether thin strokes disappear, noise remains, or neighbouring strokes merge.
6. Download the processed PNG and matching JSON experiment record.
7. Record observations separately and repeat on a representative range of inscription images.

## Important research note

This application is an image-preprocessing and experimentation tool. It does **not** itself perform character segmentation, character recognition or OCR, and it does not claim to improve recognition accuracy. The best preprocessing settings must be established empirically using representative inscription images and, where available, labelled ground-truth data. Some filters and morphological operations can erase, distort, break or merge genuine character strokes.

## Repository contents

```text
KALVETTU-Binarisation-Studio/
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Current status

Version 2.0.0 — preprocessing interface and operations implemented; systematic evaluation on inscription samples is a separate ongoing research task.
