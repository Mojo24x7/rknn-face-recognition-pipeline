# RKNN Face Recognition Pipeline

High-performance face detection and recognition pipeline for **Rockchip RK3588** and similar NPU-based boards.

This service is designed to run as:

- a **bare-metal** Flask app on an RK3588 board, or
- a **Docker container** (e.g. on a Rock 5B),
- optionally as a **K3s microservice** in a cluster,

and is intended to be used both:

- **Standalone** – HTTP API for face detection/recognition, or  
- **As a backend** – e.g. called by the *Canon EOS Studio Remote* app after each capture.

>  **Models are _not_ included.**  
> You download the RKNN models yourself from the original projects (AuraFace + YOLO-face-RKNN) under their licenses, and place them in a local `models/` folder.

---

## Features

- **RKNN-accelerated face detection**
  - Uses a YOLO-based face detector converted to RKNN.
  - Runs on the Rockchip NPU for real-time performance.

- **RKNN-accelerated face embeddings**
  - Uses an AuraFace-based embedding model converted to RKNN.
  - Produces stable feature vectors for recognition, clustering, or similarity search.

- **Unified pipeline core**
  - `pipeline_core.py` coordinates detection + embedding.
  - Supports multiple faces per image.

- **HTTP API with Flask**
  - `app_rknn_pipeline.py` exposes a simple JSON API.
  - Endpoints include health checks and image processing (exact routes documented in the code).
  - Logs and timing via `coloredlogs` / `tqdm` for debugging.

- **Container-friendly design**
  - Minimal `python:3.11-slim` base image.
  - Only runtime libraries installed (no build toolchain needed).
  - Suitable for Docker and K3s deployment.

- **Separation of code vs. models**
  - This repo contains **only** Python code and wiring.
  - Models are loaded from local `.rknn` files pointed to in configuration.

---

## Repository Structure

A typical layout looks like:

```text
rknn-face-recognition-pipeline/
  app_rknn_pipeline.py   # Flask app / HTTP API
  pipeline_core.py       # Detection + embedding pipeline orchestration
  auraface_embedder.py   # AuraFace-based embedding helper (RKNN)
  yoloface_detector.py   # YOLO-based face detector (RKNN)
  Dockerfile
  requirements.txt
  README.md
  LICENSE                # Apache-2.0 (for this repo's code)

  models/                # NOT committed; you create this and drop .rknn files here
    auraface-v1-rk3588.rknn
    yolo-face-rk3588.rknn

  data/                  # Optional: test images (not required)
```

You can adjust paths in the Python files to match your actual `models/` directory.

---

## Models (not included in this repo)

This repository **does not** redistribute any model weights.  
You must download / convert them yourself from the original sources, which are licensed under **Apache-2.0**.

### 1. AuraFace embeddings

- **Base model:** `fal/AuraFace-v1` on Hugging Face (Apache-2.0).  
- **RKNN-converted model:** `dulimov/AuraFace-v1-rk3588` on Hugging Face (Apache-2.0).  


Hugging Face: https://huggingface.co/dulimov/AuraFace-v1-rk3588


Typical workflow:

1. Visit the RKNN-converted model page (e.g. `dulimov/AuraFace-v1-rk3588`) and download the `.rknn` file.
2. Place it under your project, for example:

   ```text
   models/auraface-v1-rk3588.rknn
   ```

3. Update `auraface_embedder.py` / config to point to this file.

Please refer to the Hugging Face model cards for any usage conditions or updates.

### 2. YOLO face detector (RKNN)

- **Code / conversion repo:** `tiwater/yolo-face-rknn` on GitHub (Apache-2.0).  

https://github.com/tiwater/yolo-face-rknn

Typical workflow:

1. Follow the README in `tiwater/yolo-face-rknn` to:
   - install RKNN toolkit / RKNN-Toolkit-Lite2,
   - convert the YOLO-based face model to RKNN.
2. Copy the resulting `.rknn` file into this repo, for example:

   ```text
   models/yolo-face-rk3588.rknn
   ```

3. Update `yoloface_detector.py` / config to use this file.

Again, please follow the original repository’s documentation and license for exact steps and allowed usage.

---

## Requirements

### Hardware

- Rockchip board with NPU, e.g. **RK3588** (Rock 5B or similar).
- Sufficient cooling (face detection + embeddings can be continuous-load).
- Optional: SSD / NVMe if you store many images or embeddings.

### System packages (host, for bare metal)

On a Debian-like system:

```bash
sudo apt update
sudo apt install -y   libgl1   libglib2.0-0
```

(These match the runtime libraries installed in the Docker image.)

You also need **RKNN-toolkit-lite2** compatible with your platform and Python version.  
See the Rockchip / RKNN documentation for installation details.

### Python dependencies

These are defined in `requirements.txt`:

```text
Flask==3.1.2
numpy==1.26.4
opencv-python-headless==4.11.0.86
scikit-image==0.25.2
Pillow==12.0.0
requests==2.32.5
tqdm==4.67.1
coloredlogs==15.0.1
psutil==7.1.3
PyYAML==6.0.3
ruamel.yaml==0.18.16
ruamel.yaml.clib==0.2.14
rknn-toolkit-lite2==2.3.2
```

Install them (ideally in a virtualenv):

```bash
python3 -m venv venv
source venv/bin/activate
pip install --no-cache-dir -r requirements.txt
```

---

## Running (Bare Metal / Direct Python)

1. **Clone the repository**

   ```bash
   git clone https://github.com/Mojo24X7/rknn-face-recognition-pipeline.git
   cd rknn-face-recognition-pipeline
   ```

2. **Create a virtual environment and install deps**

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install --no-cache-dir -r requirements.txt
   ```

3. **Prepare models**

   - Create a `models/` folder.
   - Copy:
     - `auraface-v1-rk3588.rknn` (from the AuraFace RKNN Hugging Face repo),
     - `yolo-face-rk3588.rknn` (converted using `tiwater/yolo-face-rknn`).

4. **Configure model paths**

   - Open `auraface_embedder.py` and `yoloface_detector.py`.
   - Confirm that the paths to the `.rknn` files match your `models/` directory.

5. **Run the Flask service**

   ```bash
   source venv/bin/activate
   python app_rknn_pipeline.py
   ```

   By default it listens on port `8091` (see `app_rknn_pipeline.py` for details).

6. **Test the API**

   Use `curl` or any HTTP client to hit the health-check or processing endpoints:

   ```bash
   curl http://<rk3588-ip>:8091/
   ```

   For image processing, see the exact routes and JSON formats in `app_rknn_pipeline.py`.

---

## Running in Docker

This repo includes a minimal `Dockerfile`:

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Only runtime libs, no build toolchain
RUN apt-get update && apt-get install -y --no-install-recommends     libgl1     libglib2.0-0     && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Only code, NOT models
COPY app_rknn_pipeline.py pipeline_core.py auraface_embedder.py yoloface_detector.py ./

ENV PYTHONUNBUFFERED=1
ENV FLASK_ENV=production

EXPOSE 8091

CMD ["python", "app_rknn_pipeline.py"]
```

### Build the image

```bash
docker build -t rknn-face-recognition-pipeline:latest .
```

### Run the container

You need to:

- mount the `models/` directory (with your `.rknn` files), and  
- ensure the container can access the NPU and RKNN runtime (this depends on your board + OS).

For a simple case where RKNN runtime is available on the host and exposed to the container:

```bash
docker run -d   --name rknn-face-pipeline   --restart unless-stopped   --net host   -v /path/to/models:/app/models   rknn-face-recognition-pipeline:latest
```

Adjust:

- `/path/to/models` on the host  
- paths inside `auraface_embedder.py` / `yoloface_detector.py` to match `/app/models/...`.

For K3s, you can reuse the same image and mount a `hostPath` or PVC into `/app/models`.

---

## Integration with Canon EOS Studio Remote (optional)

This service is designed to complement the **Canon EOS Studio Remote** project:  https://github.com/Mojo24x7/canon-eos-studio-remote

- Canon app captures an image and writes it to disk.
- It then sends an HTTP request to this RKNN pipeline with:
  - image path / URL,
  - optional metadata (timestamp, GPS, etc.).
- The pipeline:
  - detects faces with YOLO-face-RKNN,
  - computes embeddings with AuraFace,
  - returns face boxes + embeddings / IDs for further use
    (e.g. tagging, notifications, or logging).

The exact payload and URL are configurable on the Canon side; see that project’s code/README for details.

---

## License

### This repository

The **source code** in this repository is intended to be licensed under the **Apache License 2.0**.  


### Third-party models & code

This project **depends** on, but does **not** bundle, the following external projects:

- **AuraFace-v1 (fal/AuraFace-v1)** – Face recognition model (Apache-2.0).  
- **AuraFace-v1-rk3588 (dulimov/AuraFace-v1-rk3588)** – RKNN-converted AuraFace model (Apache-2.0).  
- **yolo-face-rknn (tiwater/yolo-face-rknn)** – YOLO-based face detector and RKNN conversion code (Apache-2.0).  

You must follow the original repositories’ licenses and usage terms when downloading or converting these models.  
This repo’s authors are *not* affiliated with the original model authors; we only provide a glue pipeline to use those models on RKNN.

---

## Credits

- **AuraFace**: thanks to the `fal` team for releasing AuraFace-v1 under Apache-2.0 on Hugging Face.  
- **RKNN AuraFace conversion**: thanks to **dulimov** for `AuraFace-v1-rk3588` (Apache-2.0).  
- **YOLO Face RKNN**: thanks to **Tiwater** for `yolo-face-rknn` and their RKNN conversion instructions (Apache-2.0).  

This project simply combines these excellent building blocks into a single RKNN-based face recognition service.
