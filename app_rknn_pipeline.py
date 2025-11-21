#!/usr/bin/env python3
"""
app_rknn_pipeline.py

Face Pipeline Dashboard for Rock-5B:

- Uses YOLOv8-face RKNN (NPU) for detection
- Uses AuraFace RKNN on NPU for embeddings
- Manages /photopipeline:
    /fotos, /face_clusters, /face_clusters_supervised, /faces,
    /faces_manual, /harvest_faces, faces_db_auraface.json
"""

from __future__ import annotations
import subprocess
import io
import re
from pathlib import Path
from typing import List, Dict, Any
import os
from flask import (
    Flask,
    jsonify,
    request,
    Response,
    send_from_directory,
)
import numpy as np
import cv2
import threading        # ← add this
import queue            # ← and this
from auraface_embedder import AuraFaceEmbedder
from yoloface_detector import YoloFaceDetector
from pipeline_core import (
    BASE_DIR,
    FOTOS_DIR,
    CLUSTERS_DIR,
    FACES_DIR,
    DB_PATH,
    MIN_DET_SCORE,
    MIN_FACE_SIZE,
    HARVEST_DIR,
    MANUAL_FACES_DIR,
    SUPER_CLUSTERS_DIR,
    get_status,
    harvest_faces,
    cluster_fotos,
    build_faces_dataset,
    build_db,
    recognize_image,
    build_db_manual,
    assign_photos_from_db,
    _crop_thumb,  # use thumbnail helper from pipeline_core
)

app = Flask(__name__)

# Singletons shared across endpoints
#detector = YoloFaceDetector(model_path="yolov8n-face.rknn")
#embedder = AuraFaceEmbedder("auraface.rknn", target="rk3588")
# Singletons shared across endpoints
YOLO_MODEL_PATH = os.environ.get("YOLO_MODEL_PATH", "/models/yolov8n-face.rknn")
AURAFACE_MODEL_PATH = os.environ.get("AURAFACE_MODEL_PATH", "/models/auraface.rknn")

detector = YoloFaceDetector(model_path=YOLO_MODEL_PATH)
#embedder = AuraFaceEmbedder(AURAFACE_MODEL_PATH, target="rk3588")
embedder = AuraFaceEmbedder(AURAFACE_MODEL_PATH)

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")


# ---------------------------------------------------------------------
# New-image async worker (for Canon Remote -> AuraFace notifications)
# ---------------------------------------------------------------------

_new_image_queue: "queue.Queue[str]" = queue.Queue()


def _new_image_worker() -> None:
    while True:
        path = _new_image_queue.get()
        try:
            app.logger.info("[/api/new-image] processing %s", path)
            # TODO: plug this into your real pipeline if you want:
            #
            # For example, in the future you could:
            #   - run harvest_faces on just this file
            #   - or drop a cropped face into HARVEST_DIR
            #   - or trigger a light-weight recognition
            #
            # For now it's just a placeholder so the endpoint
            # doesn't block and you can see that it's called.
        except Exception:
            app.logger.exception("Error handling new image: %s", path)
        finally:
            _new_image_queue.task_done()


# Start background worker thread
threading.Thread(target=_new_image_worker, daemon=True).start()


# ---------------------------------------------------------------------
# Simple HTML UI
# ---------------------------------------------------------------------

INDEX_HTML = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Face Pipeline Dashboard (RK3588)</title>
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <style>
    :root {{
      color-scheme: dark;
    }}
    body {{
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #05060a;
      color: #e5e7eb;
      margin: 0;
      padding: 0;
    }}
    header {{
      padding: 12px 16px;
      background: radial-gradient(circle at top left, #1f2937, #020617);
      border-bottom: 1px solid #111827;
      position: sticky;
      top: 0;
      z-index: 40;
    }}
    h1 {{
      margin: 0;
      font-size: 20px;
      letter-spacing: 0.03em;
    }}
    .subhead {{
      font-size: 12px;
      color: #9ca3af;
      margin-top: 2px;
    }}

    .container {{
      padding: 16px;
      max-width: 1200px;
      margin: 0 auto;
    }}

    .layout-main {{
      display: flex;
      gap: 16px;
      align-items: flex-start;
    }}

    .main-column {{
      flex: 3;
      display: flex;
      flex-direction: column;
      gap: 16px;
    }}

    .side-column {{
      flex: 1;
      display: flex;
      flex-direction: column;
      gap: 16px;
      position: sticky;
      top: 78px;
    }}

    @media (max-width: 900px) {{
      .layout-main {{
        flex-direction: column;
      }}
      .side-column {{
        position: static;
      }}
    }}

    .card {{
      background: radial-gradient(circle at top left, #111827, #020617);
      border-radius: 12px;
      padding: 14px 16px;
      border: 1px solid #1f2937;
      box-shadow: 0 18px 45px rgba(0,0,0,0.55);
    }}
    .card h2 {{
      margin: 0 0 8px 0;
      font-size: 16px;
    }}
    .card h3 {{
      margin: 0 0 6px 0;
      font-size: 14px;
    }}

    .row {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 8px;
    }}

    .field-inline {{
      display: inline-flex;
      align-items: center;
      gap: 4px;
      font-size: 13px;
    }}

    button {{
      background: linear-gradient(to right, #2563eb, #4f46e5);
      color: white;
      border: none;
      border-radius: 999px;
      padding: 6px 14px;
      font-size: 13px;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      box-shadow: 0 8px 20px rgba(37, 99, 235, 0.4);
    }}
    button.secondary {{
      background: #111827;
      border: 1px solid #374151;
      box-shadow: none;
    }}
    button.ghost {{
      background: transparent;
      border: 1px solid #374151;
      box-shadow: none;
    }}
    button.small-btn {{
      padding: 3px 10px;
      font-size: 11px;
    }}
    button:disabled {{
      opacity: 0.5;
      cursor: default;
      box-shadow: none;
    }}

    input[type="number"],
    input[type="text"],
    select {{
      background: #020617;
      border-radius: 999px;
      border: 1px solid #273549;
      padding: 4px 9px;
      font-size: 13px;
      color: #e5e7eb;
      outline: none;
    }}
    select {{
      padding-right: 24px;
    }}
    input[type="file"] {{
      color: #e5e7eb;
      font-size: 13px;
    }}

    .status-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
      gap: 8px;
      margin-top: 8px;
    }}
    .status-item {{
      background: #020617;
      border-radius: 10px;
      padding: 8px;
      font-size: 13px;
      border: 1px solid #111827;
    }}
    .status-item .label {{
      color: #9ca3af;
      font-size: 11px;
    }}
    .status-item .value {{
      font-size: 15px;
      font-weight: 600;
      margin-top: 2px;
    }}

    .small-text {{
      font-size: 12px;
      color: #9ca3af;
    }}

    .badge {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 11px;
      background: #020617;
      border: 1px solid #374151;
    }}
    .badge.ok {{
      border-color: #059669;
      color: #6ee7b7;
    }}
    .badge.warn {{
      border-color: #eab308;
      color: #facc15;
    }}
    .badge.err {{
      border-color: #dc2626;
      color: #fecaca;
    }}

    .log {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
      font-size: 12px;
      background: #020617;
      border-radius: 8px;
      padding: 8px;
      height: 72vh;
      overflow-y: auto;
      white-space: pre-wrap;
      border: 1px solid #111827;
    }}

    .result-box {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
      font-size: 12px;
      background: #020617;
      border-radius: 8px;
      padding: 8px;
      white-space: pre-wrap;
      border: 1px dashed #1f2937;
      min-height: 40px;
    }}

    .cluster-layout {{
      display: grid;
      grid-template-columns: minmax(180px, 220px) 1fr;
      gap: 10px;
    }}
    @media (max-width: 900px) {{
      .cluster-layout {{
        grid-template-columns: 1fr;
      }}
    }}

    .cluster-list {{
      max-height: 260px;
      overflow-y: auto;
      border-radius: 8px;
      border: 1px solid #111827;
      background: #020617;
      padding: 4px;
      font-size: 13px;
    }}
    .cluster-item {{
      padding: 4px 6px;
      border-radius: 6px;
      cursor: pointer;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }}
    .cluster-item span {{
      pointer-events: none;
    }}
    .cluster-item:hover {{
      background: rgba(37, 99, 235, 0.12);
    }}
    .cluster-item.selected {{
      background: rgba(37, 99, 235, 0.22);
      border: 1px solid rgba(59, 130, 246, 0.6);
    }}

    .thumb-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(80px, 1fr));
      gap: 6px;
      max-height: 260px;
      overflow-y: auto;
    }}
    .thumb {{
      position: relative;
      cursor: pointer;
      border-radius: 8px;
      overflow: hidden;
      border: 2px solid transparent;
      background: #020617;
    }}
    .thumb img {{
      display: block;
      width: 100%;
      height: 80px;
      object-fit: cover;
    }}
    .thumb span {{
      position: absolute;
      bottom: 2px;
      right: 4px;
      font-size: 9px;
      background: rgba(0,0,0,0.6);
      padding: 1px 4px;
      border-radius: 999px;
    }}
    .thumb.selected {{
      border-color: #2563eb;
    }}

    /* Floating NPU card bottom-right */
    #npu-float {{
      position: fixed;
      right: 8px;
      bottom: 8px;
      width: 220px;
      z-index: 60;
      background: radial-gradient(circle at top left, #111827, #020617);
      border-radius: 12px;
      border: 1px solid #1f2937;
      box-shadow: 0 18px 45px rgba(0,0,0,0.8);
      padding: 8px 10px;
    }}
    #npu-float h2 {{
      margin-top: 0;
      margin-bottom: 4px;
      font-size: 14px;
    }}
    #npu-float .small-text {{
      font-size: 11px;
    }}
    #npu-float .status-grid {{
      margin-top: 4px;
      grid-template-columns: 1fr;
    }}

    @media (max-width: 600px) {{
      #npu-float {{
        left: 8px;
        right: 8px;
        width: auto;
      }}
    }}
        .npu-pill {{
      display: inline-block;
      margin-left: 8px;
      padding: 2px 10px;
      border-radius: 999px;
      font-size: 11px;
      border: 1px solid #374151;
      background: #020617;
    }}
    .npu-idle {{
      border-color: #4b5563;
      color: #9ca3af;
    }}
    .npu-busy {{
      border-color: #22c55e;
      color: #bbf7d0;
    }}
    .npu-error {{
      border-color: #f97373;
      color: #fecaca;
    }}
    .npu-meta {{
      font-size: 11px;
      color: #9ca3af;
      margin-top: 2px;
    }}

  </style>
</head>
<body>
  <header>
    <h1>Face Pipeline Dashboard — Rock-5B (YOLOv8-face + AuraFace RKNN)</h1>
    <div class="subhead">
      Base dir: <code>{BASE_DIR}</code>
    </div>
  </header>

  <div class="container">
    <div class="layout-main">
      <!-- MAIN COLUMN -------------------------------------------------->
      <div class="main-column">
        <!-- STATUS CARD -->
        <div class="card" id="status-card">
          <h2>Status</h2>
          <div class="small-text">
            Quick view of your pipeline folders under <code>{BASE_DIR}</code>.
          </div>
          <div class="status-grid" id="status-grid"></div>
          <div class="row" style="margin-top:10px;">
            <button id="btn-refresh" onclick="refreshStatus()">
              🔄 Refresh status
            </button>
            <button class="secondary small-btn" onclick="window.location.href='/harvest';">
              🧩 Open Harvest Labeler
            </button>
          </div>
        </div>

        <!-- HARVEST CARD (STEP 0) -->
        <div class="card">
          <h2>Step 0 — Harvest Faces (thumbnails)</h2>
          <div class="small-text">
            Scan all photos in <code>/fotos</code>, cut out faces, and
            place them into <code>/harvest_faces</code> ready for manual naming.
            This step is safe – it <b>does not</b> move or delete your original photos.
          </div>
          <div class="row" style="margin-top:8px;">
            <div class="field-inline">
              <label>
                Detection confidence
                <input id="harvest-min-score" type="number" step="0.01" value="0.82">
              </label>
            </div>
            <div class="field-inline">
              <label>
                Ignore faces smaller than (pixels)
                <input id="harvest-min-size" type="number" step="1" value="40">
              </label>
            </div>
          </div>
          <div class="small-text" style="margin-top:4px;">
            <b>Easy rule:</b> keep confidence between <code>0.80</code> and <code>0.85</code>.
            Lower = finds more faces but more mistakes. Higher = fewer, cleaner faces.
          </div>

          <div class="row" style="margin-top:8px;">
                        <button id="btn-harvest" onclick="runHarvestFaces()">🚜 Run Harvest</button>

            <button class="secondary" onclick="window.location.href='/harvest';">
              🧩 Open Labeler
            </button>
          </div>
        </div>

        <!-- CLUSTER VIEWER CARD -->
        <div class="card">
          <h2>Clusters (auto & supervised)</h2>
          <div class="small-text">
            Browse and tidy clusters. Use supervised mode to clean up
            <code>unknown</code> by moving photos into named persons.
          </div>

          <div class="row" style="margin-top:6px;">
            <label class="field-inline">
              <input type="radio" name="clusters-mode" value="auto"
                     onchange="onClustersModeChange('auto')">
              Auto clusters (<code>/face_clusters</code>)
            </label>
            <label class="field-inline">
              <input type="radio" name="clusters-mode" value="supervised" checked
                     onchange="onClustersModeChange('supervised')">
              Supervised (<code>/face_clusters_supervised</code>)
            </label>
          </div>

          <div class="cluster-layout" style="margin-top:10px;">
            <div>
              <h3 style="display:flex;justify-content:space-between;align-items:center;">
                Clusters
                <span class="badge" id="clusters-count">0</span>
              </h3>
              <div class="cluster-list" id="clusters-list">
                <!-- filled by JS -->
              </div>
              <div class="row" style="margin-top:8px;">
                <button class="secondary small-btn" onclick="loadClusters(clustersMode)">
                  🔄 Reload clusters
                </button>
              </div>
            </div>

            <div>
              <h3 style="display:flex;justify-content:space-between;align-items:center;">
                Images in cluster
                <span class="badge" id="cluster-images-count">0</span>
              </h3>
              <div class="small-text" id="cluster-name-label">(no cluster selected)</div>
              <div class="thumb-grid" id="cluster-images-grid"></div>

              <div class="row" style="margin-top:8px;">
                <select id="cluster-reassign-target">
                  <option value="">Move → select target cluster</option>
                </select>
                <button class="secondary small-btn" onclick="reassignSelectedImages()">
                  ✋ Move selected
                </button>
              </div>
              <div class="small-text" style="margin-top:4px;">
                Tip: In supervised mode, open <code>unknown</code>, select faces and move
                them directly into the right person cluster.
              </div>
            </div>
          </div>
        </div>

        <!-- PIPELINE CARD -->
        <div class="card">
          <h2>Core Pipeline</h2>
          <div class="small-text">
            Classic path:
            <ol style="margin-top:6px;margin-bottom:4px;padding-left:18px;">
              <li><code>/fotos</code> → auto clusters in <code>/face_clusters</code></li>
              <li><code>/face_clusters</code> → aligned faces in <code>/faces</code></li>
              <li><code>/faces</code> → DB <code>faces_db_auraface.json</code></li>
            </ol>
            Manual / supervised path:
            <br/>
            <code>/harvest_faces</code> → <code>/faces_manual/&lt;person&gt;</code>
            → DB → assign into <code>/face_clusters_supervised/&lt;person&gt;</code>.
          </div>
          <div class="row" style="margin-top:10px;">
            <button onclick="runCluster()">1️⃣ Cluster /fotos → /face_clusters</button>
            <button onclick="runFaces()" class="secondary">
              2️⃣ Build /faces dataset
            </button>
            <button onclick="runDB()" class="secondary">
              3️⃣ Build DB from /faces
            </button>
          </div>
<div class="row" style="margin-top:6px;">
  <button onclick="runDBManual()" class="secondary">
    🧠 Build DB from /faces_manual
  </button>

  <div class="field-inline">
    <label>Assign thr:
      <input id="assign-thr" type="number" step="0.01" min="0" max="1" value="0.80">
    </label>
  </div>

  <button onclick="runAssignFromDb()" class="secondary">
    🎯 Assign /fotos from DB → supervised
  </button>
</div>

          <div class="row" style="margin-top:6px;">
            <div class="field-inline">
              <label>Manual DB hint:
                <input id="db-manual-threshold" type="number" step="0.01" value="0.70">
              </label>
            </div>
            <div class="field-inline">
              <label>Assign score ≥
                <input id="assign-threshold" type="number" step="0.01" value="0.80">
              </label>
            </div>
          <div class="small-text" style="margin-top:4px;">
            <b>Assign score ≥</b> controls how confident the system must be
            before auto-assigning a person. For non-experts, leave it at <code>0.80</code>.
          </div>

          </div>
        </div>

        <!-- RECOGNITION CARD -->
        <div class="card">
          <h2>Test recognition</h2>
          <div class="small-text">
            Upload a photo to see who the system thinks it is,
            using the current DB and AuraFace embeddings.
          </div>
          <div class="row" style="margin-top:8px;">
            <input type="file" id="file-input" accept="image/*" />
            <button onclick="runRecognize()">🔍 Recognize</button>
          </div>

          <!-- NEW: controls for thresholds -->
          <div class="row" style="margin-top:6px;">
            <div class="field-inline">
              <label>
                Detector thr
                <input id="rec-det-thr"
                       type="number"
                       step="0.01"
                       min="0"
                       max="1"
                       value="0.70">
              </label>
            </div>
            <div class="field-inline">
              <label>
                Accept score ≥
                <input id="rec-accept-score"
                       type="number"
                       step="0.01"
                       min="0"
                       max="1"
                       value="0.80">
              </label>
            </div>
          </div>

          <div id="rec-result" class="result-box" style="margin-top:8px;"></div>
        </div>
      </div>

      <!-- SIDE COLUMN: GLOBAL LOG ------------------------------------->
      <div class="side-column">
        <div class="card">
          <h2>Activity log</h2>
          <div class="small-text">
            All steps write here (harvest, clustering, supervised moves, etc.).
          </div>
          <div class="log" id="global-log"></div>
        </div>
      </div>
    </div>
  </div>

  <!-- FLOATING NPU CARD (always visible) ------------------------------->
  <div id="npu-float">
    <h2>
      NPU
      <span id="npu-state-pill" class="npu-pill npu-idle">Idle</span>
    </h2>
    <div class="status-grid">
      <div class="status-item">
        <div class="label">Load</div>
        <div class="value"><span id="npu-load-text">--</span></div>
      </div>
    </div>
    <div class="npu-meta">
      Raw: <span id="npu-load-raw" style="word-break: break-all;">n/a</span>
    </div>
    <div class="npu-meta">
      Last update: <span id="npu-last-update">never</span><br/>
      Source: <code>/sys/kernel/debug/rknpu/load</code>
    </div>
    <div class="row" style="margin-top:6px;">
      <button class="ghost small-btn" onclick="refreshNpu(true)">
        🔄 Refresh NPU now
      </button>
    </div>
  </div>


  <script>
    let clustersMode = 'supervised';  // default for your workflow
    let clustersCache = [];
    let selectedClusterName = null;
    let selectedClusterImages = new Set();

    function appendLog(msg) {{
      const area = document.getElementById('global-log');
      if (!area) return;
      const ts = new Date().toISOString().replace('T',' ').slice(0,19);
      area.textContent += '[' + ts + '] ' + msg + '\\n';
      area.scrollTop = area.scrollHeight;
    }}

    async function refreshStatus() {{
      const grid = document.getElementById('status-grid');
      const btn = document.getElementById('btn-refresh');
      if (btn) {{
        btn.disabled = true;
        btn.textContent = 'Refreshing...';
      }}
      try {{
        const res = await fetch('/api/status');
        const data = await res.json();
        grid.innerHTML = '';

        const items = [
          ['Fotos', (data.fotos?.images ?? 0) + ' images'],
          ['Harvest faces', data.harvest?.faces ?? 0],
          ['Auto clusters', data.clusters?.people_dirs ?? 0],
          ['Faces dirs', data.faces?.people_dirs ?? 0],
          ['Faces total', data.faces?.total_faces ?? 0],
          ['DB people', data.db?.people ?? 0],
          ['DB exists', data.db?.exists ? 'yes' : 'no'],
        ];

        for (const [label, value] of items) {{
          const div = document.createElement('div');
          div.className = 'status-item';
          div.innerHTML = '<div class="label">' + label + '</div>' +
                          '<div class="value">' + value + '</div>';
          grid.appendChild(div);
        }}
      }} catch (e) {{
        console.error(e);
        appendLog('Status ERROR: ' + e);
      }} finally {{
        if (btn) {{
          btn.disabled = false;
          btn.textContent = 'Refresh status';
        }}
      }}
    }}

    let npuTimer = null;
    let npuLastPercent = null;

    function updateNpuUi(data) {{
      const txtEl = document.getElementById('npu-load-text');
      const rawEl = document.getElementById('npu-load-raw');
      const pill = document.getElementById('npu-state-pill');
      const tsEl = document.getElementById('npu-last-update');

      if (!txtEl || !rawEl || !pill || !tsEl) return;

      if (data.error) {{
        txtEl.textContent = 'err';
        rawEl.textContent = data.error;
        pill.textContent = 'Error';
        pill.className = 'npu-pill npu-error';
        tsEl.textContent = new Date().toLocaleTimeString();
        return;
      }}

      const pct = data.percent;
      const raw = data.raw || '';
      npuLastPercent = pct;

      if (pct !== null && pct !== undefined) {{
        txtEl.textContent = pct.toString() + '%';
      }} else {{
        txtEl.textContent = '--';
      }}
      rawEl.textContent = raw;
      tsEl.textContent = new Date().toLocaleTimeString();

      if (pct === null || pct === undefined) {{
        pill.textContent = 'Unknown';
        pill.className = 'npu-pill npu-error';
      }} else if (pct < 5) {{
        pill.textContent = 'Idle';
        pill.className = 'npu-pill npu-idle';
      }} else {{
        pill.textContent = 'Busy';
        pill.className = 'npu-pill npu-busy';
      }}
    }}

    async function refreshNpu(forceLog = false) {{
      try {{
        const res = await fetch('/api/npu_load');
        const data = await res.json();
        updateNpuUi(data);
        if (forceLog) {{
          appendLog('NPU: ' + (data.percent ?? '--') + '% — ' + (data.raw || ''));
        }}
      }} catch (e) {{
        console.error(e);
        updateNpuUi({{ error: String(e) }});
        if (forceLog) {{
          appendLog('NPU ERROR: ' + e);
        }}
      }}
    }}

    function startNpuPolling(intervalMs = 1500) {{
      if (npuTimer) {{
        clearInterval(npuTimer);
      }}
      npuTimer = setInterval(() => refreshNpu(false), intervalMs);
    }}
        // Call this at the start of long operations to temporarily poll faster
    function bumpNpuPolling() {{
      startNpuPolling(400);      // poll fast while busy
      setTimeout(() => startNpuPolling(1500), 12000);  // back off after 12s
    }}

    async function runHarvestFaces() {{
      const minScore = parseFloat(
        document.getElementById('harvest-min-score').value || '0.8'
      );
      const minSize = parseInt(
        document.getElementById('harvest-min-size').value || '40',
        10
      );

      const btn = document.getElementById('btn-harvest');
      if (btn) {{
        btn.disabled = true;
        btn.textContent = 'Working...';
      }}

      bumpNpuPolling();
      appendLog(
        'HARVEST: starting (confidence>=' + minScore.toFixed(2) +
        ', min_face_size=' + minSize + 'px) ...'
      );

      try {{
        const res = await fetch('/api/harvest_faces', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify({{
            min_score: minScore,
            min_size: minSize
          }})
        }});
        const data = await res.json();
        if (!res.ok || data.error) {{
          appendLog('HARVEST ERROR: ' + (data.error || res.statusText));
          return;
        }}
        appendLog(
          'HARVEST: ' + data.faces_detected + ' faces detected, ' +
          data.faces_kept + ' kept, ' +
          data.no_face_images.length + ' images with no face.'
        );
      }} catch (e) {{
        console.error(e);
        appendLog('HARVEST ERROR: ' + e);
      }} finally {{
        if (btn) {{
          btn.disabled = false;
          btn.textContent = '🚜 Run Harvest';
        }}
      }}

      if (typeof refreshStatus === 'function') {{
        refreshStatus();
      }}
    }}


    // -------------------- CLUSTERS VIEWER -----------------------------

    async function loadClusters(mode) {{
      clustersMode = mode || clustersMode;
      selectedClusterName = null;
      selectedClusterImages = new Set();

      appendLog('CLUSTERS: loading (' + clustersMode + ') ...');

      try {{
        const res = await fetch('/api/clusters?mode=' + encodeURIComponent(clustersMode));
        const data = await res.json();
        if (!res.ok || data.error) {{
          appendLog('CLUSTERS ERROR: ' + (data.error || res.statusText));
          return;
        }}
        clustersCache = data.clusters || [];
        renderClusterList();
        appendLog('CLUSTERS: loaded ' + clustersCache.length + ' clusters (' + clustersMode + ').');
      }} catch (e) {{
        console.error(e);
        appendLog('CLUSTERS ERROR: ' + e);
      }}
    }}

    function renderClusterList() {{
      const listEl = document.getElementById('clusters-list');
      const countEl = document.getElementById('clusters-count');
      const targetSel = document.getElementById('cluster-reassign-target');
      listEl.innerHTML = '';
      targetSel.innerHTML = '<option value="">Move → select target cluster</option>';

      (clustersCache || []).forEach(c => {{
        const row = document.createElement('div');
        row.className = 'cluster-item' + (c.name === selectedClusterName ? ' selected' : '');
        row.dataset.name = c.name;
        row.innerHTML =
          '<span>' + c.name + '</span>' +
          '<span class="small-text">' + c.images_count + '</span>';
        row.addEventListener('click', () => {{
          previewCluster(c.name);
        }});
        listEl.appendChild(row);

        const opt = document.createElement('option');
        opt.value = c.name;
        opt.textContent = c.name + ' (' + c.images_count + ')';
        targetSel.appendChild(opt);
      }});

      countEl.textContent = (clustersCache || []).length.toString();
      document.getElementById('cluster-images-grid').innerHTML = '';
      document.getElementById('cluster-images-count').textContent = '0';
      document.getElementById('cluster-name-label').textContent = '(no cluster selected)';
    }}

    async function previewCluster(name) {{
      if (!name) return;
      selectedClusterName = name;
      selectedClusterImages = new Set();

      const labelEl = document.getElementById('cluster-name-label');
      labelEl.textContent = name;

      const grid = document.getElementById('cluster-images-grid');
      grid.innerHTML = '';
      document.getElementById('cluster-images-count').textContent = '0';

      // update selected style in list
      Array.from(document.querySelectorAll('.cluster-item')).forEach(el => {{
        el.classList.toggle('selected', el.dataset.name === name);
      }});

      try {{
        const res = await fetch(
          '/api/cluster_images?mode=' + encodeURIComponent(clustersMode) +
          '&cluster=' + encodeURIComponent(name)
        );
        const data = await res.json();
        if (!res.ok || data.error) {{
          appendLog('CLUSTERS images ERROR: ' + (data.error || res.statusText));
          return;
        }}
        const images = data.images || [];
        document.getElementById('cluster-images-count').textContent = images.length.toString();

        images.forEach(img => {{
          const wrap = document.createElement('div');
          wrap.className = 'thumb';
          wrap.dataset.filename = img.name;

          const image = document.createElement('img');
          image.src = img.url;

          const cap = document.createElement('span');
          cap.textContent = img.name;

          wrap.appendChild(image);
          wrap.appendChild(cap);

          wrap.addEventListener('click', () => {{
            const fname = img.name;
            if (wrap.classList.contains('selected')) {{
              wrap.classList.remove('selected');
              selectedClusterImages.delete(fname);
            }} else {{
              wrap.classList.add('selected');
              selectedClusterImages.add(fname);
            }}
          }});

          grid.appendChild(wrap);
        }});

        appendLog('CLUSTERS: preview "' + name + '" (' + images.length + ' images).');
      }} catch (e) {{
        console.error(e);
        appendLog('CLUSTERS images ERROR: ' + e);
      }}
    }}

    async function reassignSelectedImages() {{
      if (!selectedClusterName) {{
        appendLog('Reassign: no cluster selected.');
        return;
      }}
      const files = Array.from(selectedClusterImages);
      if (!files.length) {{
        appendLog('Reassign: no images selected. Click thumbnails first.');
        return;
      }}
      const targetSel = document.getElementById('cluster-reassign-target');
      if (!targetSel || !targetSel.value) {{
        appendLog('Reassign: no target cluster selected.');
        return;
      }}
      const toCluster = targetSel.value;
      if (toCluster === selectedClusterName) {{
        appendLog('Reassign: source and target cluster are the same.');
        return;
      }}

      const fromCluster = selectedClusterName;  // keep before reload

      appendLog(
        'Reassign: moving ' + files.length + ' images from "' +
        fromCluster + '" → "' + toCluster + '" (' + clustersMode + ') ...'
      );

      try {{
        const res = await fetch('/api/reassign_cluster_images', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify({{
            mode: clustersMode,
            from_cluster: fromCluster,
            to_cluster: toCluster,
            filenames: files
          }})
        }});
        const data = await res.json();
        if (!res.ok || data.error) {{
          appendLog('Reassign ERROR: ' + (data.error || res.statusText));
          return;
        }}
        const movedCount = (data.moved || []).length;
        appendLog(
          'Reassign: moved ' + movedCount +
          ' images from "' + fromCluster + '" to "' + toCluster + '".'
        );

        selectedClusterImages = new Set();
        await loadClusters(clustersMode);
        if (fromCluster) {{
          await previewCluster(fromCluster);
        }}
      }} catch (e) {{
        console.error(e);
        appendLog('Reassign ERROR: ' + e);
      }}
    }}

    function onClustersModeChange(mode) {{
      clustersMode = mode;
      loadClusters(clustersMode);
    }}

    // -------------------- PIPELINE ACTIONS ----------------------------

    async function runCluster() {{
      bumpNpuPolling();
      const thr = 0.84;
      appendLog('PIPELINE: clustering /fotos → /face_clusters (thr=' + thr + ') ...');
      try {{
        const res = await fetch('/api/run_cluster', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify({{ threshold: thr }})
        }});
        const data = await res.json();
        if (!res.ok || data.error) {{
          appendLog('PIPELINE cluster ERROR: ' + (data.error || res.statusText));
          return;
        }}
        appendLog(
          'PIPELINE: cluster done — ' +
          (data.clusters?.length || 0) + ' clusters, ' +
          (data.no_face?.length || 0) + ' images without faces.'
        );
        refreshStatus();
        if (clustersMode === 'auto') {{
          loadClusters('auto');
        }}
      }} catch (e) {{
        console.error(e);
        appendLog('PIPELINE cluster ERROR: ' + e);
      }}
    }}

    async function runFaces() {{
      bumpNpuPolling();
      appendLog('PIPELINE: building /faces dataset from /face_clusters ...');
      try {{
        const res = await fetch('/api/build_faces', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify({{ quality_filter: true }})
        }});
        const data = await res.json();
        if (!res.ok || data.error) {{
          appendLog('PIPELINE faces ERROR: ' + (data.error || res.statusText));
          return;
        }}
        appendLog(
          'PIPELINE: /faces dataset — ' + (data.people_count || 0) +
          ' people, ' + (data.total_faces || 0) + ' faces.'
        );
        refreshStatus();
      }} catch (e) {{
        console.error(e);
        appendLog('PIPELINE faces ERROR: ' + e);
      }}
    }}

    async function runDB() {{
      bumpNpuPolling();
      appendLog('PIPELINE: building DB from /faces ...');
      try {{
        const res = await fetch('/api/build_db', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }}
        }});
        const data = await res.json();
        if (!res.ok || data.error) {{
          appendLog('PIPELINE DB ERROR: ' + (data.error || res.statusText));
          return;
        }}
        appendLog(
          'PIPELINE: DB built from /faces — ' +
          (data.people?.length || 0) + ' identities.'
        );
        refreshStatus();
      }} catch (e) {{
        console.error(e);
        appendLog('PIPELINE DB ERROR: ' + e);
      }}
    }}

    async function runDBManual() {{
      bumpNpuPolling();
      let thr = 0.70;
      const el = document.getElementById('db-manual-threshold');
      if (el) {{
        const v = parseFloat(el.value || '0.70');
        if (Number.isFinite(v)) thr = v;
      }}
      appendLog('PIPELINE: building DB from /faces_manual (threshold_hint=' + thr.toFixed(2) + ') ...');
      try {{
        const res = await fetch('/api/build_db_manual', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify({{ threshold_hint: thr }})
        }});
        const data = await res.json();
        if (!res.ok || data.error) {{
          appendLog('PIPELINE manual DB ERROR: ' + (data.error || res.statusText));
          return;
        }}
        appendLog(
          'PIPELINE: DB built from /faces_manual — ' +
          (data.people?.length || 0) + ' identities.'
        );
        refreshStatus();
      }} catch (e) {{
        console.error(e);
        appendLog('PIPELINE manual DB ERROR: ' + e);
      }}
    }}

    async function runAssignFromDb() {{
      bumpNpuPolling();
      let thr = 0.80;
      const el = document.getElementById('assign-threshold');
      if (el) {{
        const v = parseFloat(el.value || '0.80');
        if (Number.isFinite(v)) thr = v;
      }}
      appendLog('PIPELINE: assigning /fotos using DB → /face_clusters_supervised (score ≥ ' + thr.toFixed(2) + ') ...');
      try {{
        const res = await fetch('/api/assign_from_db', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify({{ threshold: thr }})
        }});
        const data = await res.json();
        if (!res.ok || data.error) {{
          appendLog('PIPELINE assign ERROR: ' + (data.error || res.statusText));
          return;
        }}
        appendLog(
          'PIPELINE: supervised clusters — ' +
          (data.clusters?.length || 0) +
          ' (output_dir=' + (data.output_dir || '') + ')'
        );
        refreshStatus();
        if (clustersMode === 'supervised') {{
          loadClusters('supervised');
        }}
      }} catch (e) {{
        console.error(e);
        appendLog('PIPELINE assign ERROR: ' + e);
      }}
    }}

// -------------------- RECOGNITION TEST ----------------------------
async function runRecognize() {{
  const inp = document.getElementById('file-input');
  const out = document.getElementById('rec-result');
  const detThrEl = document.getElementById('rec-det-thr');
  const accThrEl = document.getElementById('rec-accept-score');

  out.textContent = '';
  if (!inp.files || !inp.files[0]) {{
    out.textContent = 'No file selected.';
    return;
  }}

  // Defaults
  let detThr = 0.70;
  let accThr = 0.80;

  if (detThrEl) {{
    const v = parseFloat(detThrEl.value || '0.70');
    if (Number.isFinite(v) && v > 0 && v < 1) detThr = v;
  }}
  if (accThrEl) {{
    const v = parseFloat(accThrEl.value || '0.80');
    if (Number.isFinite(v) && v > 0 && v < 1) accThr = v;
  }}

  const fd = new FormData();
  fd.append('file', inp.files[0]);

  const url =
    '/api/recognize?thr=' + encodeURIComponent(detThr.toFixed(2)) +
    '&accept=' + encodeURIComponent(accThr.toFixed(2));

  appendLog(
    'RECOGNIZE: sending test image (thr=' +
    detThr.toFixed(2) + ', accept≥' + accThr.toFixed(2) + ') ...'
  );

  try {{
    const res = await fetch(url, {{
      method: 'POST',
      body: fd
    }});
    const data = await res.json();
    if (!res.ok || data.error) {{
      out.textContent = 'Error: ' + (data.error || res.statusText);
      appendLog('RECOGNIZE ERROR: ' + (data.error || res.statusText));
      return;
    }}
    const faces = data.faces || [];
    if (!faces.length) {{
      out.textContent = 'No faces detected.';
      appendLog('RECOGNIZE: no faces detected.');
      return;
    }}

    let txt = '';
    faces.forEach((f, idx) => {{
      const label = f.best_label || 'Unknown';
      const scoreStr = (typeof f.score === 'number')
        ? f.score.toFixed(3)
        : String(f.score ?? 'n/a');

      const isUnknown = (label === 'Unknown');
      const note = isUnknown
        ? ' (no known person above threshold)'
        : '';

      txt +=
        'Face #' + (idx + 1) + ': ' + label +
        '  [score=' + scoreStr +
        ', verdict=' + f.verdict + ']' + note + '\\n';
    }});

    out.textContent = txt;
    appendLog('RECOGNIZE: ' + faces.length +
              ' faces found. Top: ' + faces[0].best_label);
  }} catch (e) {{
    console.error(e);
    out.textContent = 'Error: ' + e;
    appendLog('RECOGNIZE ERROR: ' + e);
  }}
}}



    document.addEventListener('DOMContentLoaded', () => {{
      clustersMode = 'supervised';
      refreshStatus();
      loadClusters(clustersMode);

      // NPU live polling
      refreshNpu(false);
      startNpuPolling(500);
    }});

  </script>
</body>
</html>
"""

# ---------------------------------------------------------------------
# Harvest Labeler HTML (unchanged core behaviour)
# ---------------------------------------------------------------------
HARVEST_HTML = """<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Face Harvest Labeler</title>
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <style>
    body {
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #0b0b0b;
      color: #e5e7eb;
      margin: 0;
      padding: 0;
    }
    header {
      padding: 12px 16px;
      background: #111827;
      border-bottom: 1px solid #1f2937;
      display: flex;
      align-items: center;
      justify-content: space-between;
    }
    h1 {
      margin: 0;
      font-size: 18px;
    }
    a {
      color: #93c5fd;
      text-decoration: none;
    }
    a:hover {
      text-decoration: underline;
    }
    .container {
      padding: 16px;
      max-width: 1100px;
      margin: 0 auto;
    }
    .layout {
      display: flex;
      gap: 16px;
      align-items: flex-start;
    }
    .panel {
      background: #111827;
      border-radius: 10px;
      border: 1px solid #1f2937;
      padding: 12px 14px;
      box-sizing: border-box;
    }
    .panel h2 {
      margin: 0 0 8px 0;
      font-size: 15px;
    }
    .thumb-panel {
      flex: 2;
      max-height: 80vh;
      overflow-y: auto;
    }
    .thumb-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(80px, 1fr));
      gap: 8px;
    }
    .thumb {
      position: relative;
      cursor: pointer;
      border-radius: 8px;
      overflow: hidden;
      border: 2px solid transparent;
    }
    .thumb img {
      display: block;
      width: 100%;
      height: 80px;
      object-fit: cover;
    }
    .thumb span {
      position: absolute;
      bottom: 2px;
      right: 4px;
      font-size: 10px;
      background: rgba(0,0,0,0.6);
      padding: 1px 4px;
      border-radius: 999px;
    }
    .thumb.selected {
      border-color: #2563eb;
    }
    .right-panel {
      flex: 1;
      max-height: 80vh;
      overflow-y: auto;
    }
    .labels-list {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 6px;
    }
    button {
      background: #2563eb;
      color: #f9fafb;
      border: none;
      border-radius: 999px;
      padding: 5px 12px;
      font-size: 13px;
      cursor: pointer;
    }
    button.secondary {
      background: #374151;
    }
    button.small-btn {
      padding: 3px 8px;
      font-size: 11px;
    }
    button:disabled {
      opacity: 0.5;
      cursor: default;
    }
    input[type="text"] {
      background: #020617;
      border-radius: 999px;
      border: 1px solid #374151;
      padding: 5px 10px;
      font-size: 13px;
      color: #e5e7eb;
      width: 100%;
      box-sizing: border-box;
    }
    .small {
      font-size: 12px;
      color: #9ca3af;
    }
    .log {
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas,
                   "Liberation Mono", "Courier New", monospace;
      font-size: 11px;
      background: #020617;
      border-radius: 8px;
      padding: 6px;
      margin-top: 8px;
      height: 80px;
      overflow-y: auto;
      white-space: pre-wrap;
    }
    .badge {
      display: inline-block;
      font-size: 11px;
      padding: 2px 8px;
      border-radius: 999px;
      border: 1px solid #374151;
      background: #020617;
      margin-left: 6px;
    }
    .label-preview {
      margin-top: 10px;
    }
    .label-preview-grid {
      margin-top: 6px;
      max-height: 220px;
      overflow-y: auto;
    }
  </style>
</head>
<body>
  <header>
    <h1>Face Harvest Labeler</h1>
    <a href="/">← Back to main dashboard</a>
  </header>

  <div class="container">
    <p class="small">
      Step 1: <strong>Click thumbnails</strong> on the left to select/deselect (you can pick many).<br/>
      Step 2: <strong>Click a label button</strong> on the right to move all selected faces into that folder.<br/>
      Labeled faces go into <code>/photopipeline/faces_manual/&lt;PersonName&gt;/</code>.
    </p>

    <div style="margin-bottom:8px;" class="small">
      Harvest dir: <code>__HARVEST_DIR__</code><br/>
      Manual labels dir: <code>__MANUAL_FACES_DIR__</code>
    </div>

    <div class="layout">
      <div class="panel thumb-panel">
        <h2>
          Harvested faces
          <span class="badge" id="faces-count">0</span>
        </h2>
        <p class="small" style="margin-top:4px;">
          Tip: you can select multiple faces and send them all to the same person.
        </p>
        <div class="thumb-grid" id="thumb-grid"></div>
      </div>

      <div class="panel right-panel">
        <h2>
          Labels / folders
          <span class="badge" id="labels-count">0</span>
        </h2>
        <div class="small">
          Click a label to move <strong>all selected</strong> faces into that folder.
          Use the 👁 button to preview what's already inside a label.
        </div>
        <div class="labels-list" id="labels-list"></div>

        <div style="margin-top:10px;">
          <div class="small">Create new label / folder:</div>
          <div style="display:flex; gap:6px; margin-top:4px;">
            <input type="text" id="new-label" placeholder="e.g. Atharv, Shankar, Mom" />
            <button id="btn-create-label">Create</button>
          </div>
        </div>

        <div class="label-preview">
          <div class="small">
            Preview of label:
            <strong id="current-label-name">(none)</strong>
            <span class="badge" id="preview-count">0</span>
          </div>
          <div id="label-preview-grid" class="thumb-grid label-preview-grid"></div>
        </div>

        <div class="log" id="log"></div>
      </div>
    </div>
  </div>

  <script>
    let selectedFilenames = new Set();
    let currentPreviewLabel = null;

    function log(msg) {
      const area = document.getElementById('log');
      const ts = new Date().toISOString().replace('T',' ').slice(0,19);
      area.textContent += '[' + ts + '] ' + msg + '\\n';
      area.scrollTop = area.scrollHeight;
    }

    function renderThumbs(images) {
      const grid = document.getElementById('thumb-grid');
      grid.innerHTML = '';
      document.getElementById('faces-count').textContent = images.length.toString();
      selectedFilenames = new Set();

      images.forEach(img => {
        const wrapper = document.createElement('div');
        wrapper.className = 'thumb';
        wrapper.dataset.filename = img.name;

        const image = document.createElement('img');
        image.src = img.url;

        const label = document.createElement('span');
        label.textContent = img.name.replace('face_','').replace('.jpg','');

        wrapper.appendChild(image);
        wrapper.appendChild(label);

        wrapper.addEventListener('click', () => {
          const name = img.name;
          if (wrapper.classList.contains('selected')) {
            wrapper.classList.remove('selected');
            selectedFilenames.delete(name);
            log('Unselected: ' + name);
          } else {
            wrapper.classList.add('selected');
            selectedFilenames.add(name);
            log('Selected: ' + name);
          }
        });

        grid.appendChild(wrapper);
      });
    }

    function renderLabels(labels) {
      const cont = document.getElementById('labels-list');
      cont.innerHTML = '';
      document.getElementById('labels-count').textContent = labels.length.toString();

      labels.forEach(label => {
        const row = document.createElement('div');
        row.style.display = 'flex';
        row.style.alignItems = 'center';
        row.style.gap = '4px';

        const btnAssign = document.createElement('button');
        btnAssign.textContent = label;
        btnAssign.className = 'secondary';
        btnAssign.addEventListener('click', () => assignToLabel(label));

        const btnPreview = document.createElement('button');
        btnPreview.textContent = '👁';
        btnPreview.className = 'secondary small-btn';
        btnPreview.title = 'Preview faces in "' + label + '"';
        btnPreview.addEventListener('click', () => previewLabel(label));

        row.appendChild(btnAssign);
        row.appendChild(btnPreview);
        cont.appendChild(row);
      });
    }

    function renderLabelPreview(label, images) {
      currentPreviewLabel = label;
      document.getElementById('current-label-name').textContent = label || '(none)';

      const grid = document.getElementById('label-preview-grid');
      grid.innerHTML = '';
      document.getElementById('preview-count').textContent = images.length.toString();

      images.forEach(img => {
        const wrapper = document.createElement('div');
        wrapper.className = 'thumb';

        const el = document.createElement('img');
        el.src = img.url;

        const cap = document.createElement('span');
        cap.textContent = img.name;

        wrapper.appendChild(el);
        wrapper.appendChild(cap);
        grid.appendChild(wrapper);
      });
    }

    async function loadHarvest() {
      try {
        const res = await fetch('/api/harvest_list');
        const data = await res.json();
        renderThumbs(data.images || []);
        renderLabels(data.labels || []);
      } catch (e) {
        console.error(e);
        log('Error loading harvest: ' + e);
      }
    }

    async function createLabel() {
      const input = document.getElementById('new-label');
      const raw = (input.value || '').trim();
      if (!raw) {
        return;
      }
      try {
        const res = await fetch('/api/harvest_create_label', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ label: raw })
        });
        const data = await res.json();
        if (data.error) {
          log('Error creating label: ' + data.error);
          return;
        }
        log('Created/ensured label folder: ' + data.label);
        input.value = '';
        await loadHarvest();
        await previewLabel(data.label);
      } catch (e) {
        console.error(e);
        log('Error creating label: ' + e);
      }
    }

    async function assignToLabel(label) {
      const filenames = Array.from(selectedFilenames);
      if (!filenames.length) {
        log('No faces selected. Click thumbnails on the left first.');
        return;
      }
      try {
        const res = await fetch('/api/harvest_assign', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ filenames, label })
        });
        const data = await res.json();
        if (data.error) {
          log('Error assigning faces: ' + data.error);
          return;
        }
        const movedCount = (data.moved || []).length;
        log('Moved ' + movedCount + ' faces → ' + data.label);
        selectedFilenames = new Set();
        await loadHarvest();
        await previewLabel(label);
      } catch (e) {
        console.error(e);
        log('Error assigning faces: ' + e);
      }
    }

    async function previewLabel(label) {
      try {
        const res = await fetch('/api/harvest_label_images?label=' + encodeURIComponent(label));
        const data = await res.json();
        if (data.error) {
          log('Error previewing label: ' + data.error);
          return;
        }
        renderLabelPreview(data.label, data.images || []);
        log('Previewed label "' + data.label + '" (' + (data.images || []).length + ' faces)');
      } catch (e) {
        console.error(e);
        log('Error previewing label: ' + e);
      }
    }

    document.addEventListener('DOMContentLoaded', () => {
      document.getElementById('btn-create-label').addEventListener('click', createLabel);
      loadHarvest();
    });
  </script>
</body>
</html>
"""
# ---------------------------------------------------------------------
# ROUTES
# ---------------------------------------------------------------------


# ---------------------------------------------------------------------
# UI ROUTES
# ---------------------------------------------------------------------

@app.route("/")
def index() -> Response:
    return Response(INDEX_HTML, mimetype="text/html")


@app.route("/harvest")
def harvest_page() -> Response:
    """
    Simple UI to sort harvested face_XXXX thumbs into person folders
    under /photopipeline/faces_manual.
    """
    html = (
        HARVEST_HTML
        .replace("__HARVEST_DIR__", str(HARVEST_DIR))
        .replace("__MANUAL_FACES_DIR__", str(MANUAL_FACES_DIR))
    )
    return Response(html, mimetype="text/html")


# ---------------------------------------------------------------------
# Static serving for harvest & manual faces (labeler)
# ---------------------------------------------------------------------

@app.route("/harvest_faces/<path:filename>")
def harvest_file(filename: str):
    return send_from_directory(str(HARVEST_DIR), filename)


@app.route("/manual_faces/<label>/<path:filename>")
def manual_face_file(label: str, filename: str):
    safe_label = re.sub(r"[^A-Za-z0-9_\- ]+", "_", label).strip()
    target_dir = MANUAL_FACES_DIR / safe_label
    return send_from_directory(str(target_dir), filename)


# ---------------------------------------------------------------------
# Static serving for cluster images (auto & supervised)
# ---------------------------------------------------------------------

@app.route("/face_clusters/<cluster>/<path:filename>")
def serve_auto_cluster_file(cluster: str, filename: str):
    """
    Serve images from /photopipeline/face_clusters/<cluster>/<filename>
    for the auto-cluster viewer.
    """
    cdir = CLUSTERS_DIR / cluster
    if not cdir.is_dir():
        return jsonify({"error": f"cluster '{cluster}' not found"}), 404
    return send_from_directory(str(cdir), filename)


@app.route("/face_clusters_supervised/<cluster>/<path:filename>")
def serve_supervised_cluster_file(cluster: str, filename: str):
    """
    Serve images from /photopipeline/face_clusters_supervised/<cluster>/<filename>
    so the dashboard thumbnails work.
    """
    cdir = SUPER_CLUSTERS_DIR / cluster
    if not cdir.is_dir():
        return jsonify({"error": f"cluster '{cluster}' not found"}), 404
    return send_from_directory(str(cdir), filename)


# ---------------------------------------------------------------------
# API: Harvest labeler
# ---------------------------------------------------------------------

@app.route("/api/harvest_list", methods=["GET"])
def api_harvest_list():
    images = []
    if HARVEST_DIR.exists():
        for p in sorted(HARVEST_DIR.iterdir()):
            if p.is_file() and p.suffix in IMAGE_EXTS:
                images.append(
                    {
                        "name": p.name,
                        "url": f"/harvest_faces/{p.name}",
                    }
                )

    labels = []
    if MANUAL_FACES_DIR.exists():
        for p in sorted(MANUAL_FACES_DIR.iterdir()):
            if p.is_dir():
                labels.append(p.name)

    return jsonify({"images": images, "labels": labels})


@app.route("/api/harvest_create_label", methods=["POST"])
def api_harvest_create_label():
    payload = request.get_json(silent=True) or {}
    raw_label = str(payload.get("label", "")).strip()
    if not raw_label:
        return jsonify({"error": "missing label"}), 400

    safe = re.sub(r"[^A-Za-z0-9_\- ]+", "_", raw_label).strip()
    if not safe:
        return jsonify({"error": "invalid label name"}), 400

    target_dir = MANUAL_FACES_DIR / safe
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    return jsonify({"ok": True, "label": safe})


@app.route("/api/harvest_assign", methods=["POST"])
def api_harvest_assign():
    payload = request.get_json(silent=True) or {}

    label_raw = str(payload.get("label", "")).strip()
    single = payload.get("filename")
    many = payload.get("filenames")

    if not label_raw:
        return jsonify({"error": "missing label"}), 400

    filenames: List[str] = []
    if many:
        filenames = [str(x).strip() for x in many if str(x).strip()]
    elif single:
        filenames = [str(single).strip()]

    if not filenames:
        return jsonify({"error": "no filenames provided"}), 400

    safe_label = re.sub(r"[^A-Za-z0-9_\- ]+", "_", label_raw).strip()
    if not safe_label:
        return jsonify({"error": "invalid label name"}), 400

    target_dir = MANUAL_FACES_DIR / safe_label
    moved = []
    errors = []

    try:
        target_dir.mkdir(parents=True, exist_ok=True)

        for fname in filenames:
            src = HARVEST_DIR / fname
            if not src.is_file():
                errors.append(
                    {"filename": fname, "error": "not found in harvest dir"}
                )
                continue

            dst = target_dir / fname
            if dst.exists():
                stem = dst.stem
                suffix = dst.suffix
                i = 1
                while True:
                    cand = target_dir / f"{stem}_{i}{suffix}"
                    if not cand.exists():
                        dst = cand
                        break
                    i += 1

            src.rename(dst)
            moved.append({"src": fname, "dst": dst.name})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

    return jsonify(
        {
            "ok": True,
            "label": safe_label,
            "moved": moved,
            "errors": errors,
        }
    )


@app.route("/api/harvest_label_images", methods=["GET"])
def api_harvest_label_images():
    label_raw = request.args.get("label", "").strip()
    if not label_raw:
        return jsonify({"error": "missing label"}), 400

    safe_label = re.sub(r"[^A-Za-z0-9_\- ]+", "_", label_raw).strip()
    if not safe_label:
        return jsonify({"error": "invalid label name"}), 400

    target_dir = MANUAL_FACES_DIR / safe_label
    if not target_dir.is_dir():
        return jsonify({"label": safe_label, "images": []})

    images = []
    for p in sorted(target_dir.iterdir()):
        if p.is_file() and p.suffix in IMAGE_EXTS:
            images.append(
                {
                    "name": p.name,
                    "url": f"/manual_faces/{safe_label}/{p.name}",
                }
            )

    return jsonify({"label": safe_label, "images": images})


# ---------------------------------------------------------------------
# API: Core pipeline
# ---------------------------------------------------------------------

# ---------------------------------------------------------------------
# API: new-image hook (called by Canon Remote via AURAFACE_NOTIFY_URL)
# ---------------------------------------------------------------------

@app.route("/api/new-image", methods=["POST"])
def api_new_image():
    """
    Accepts notification of a new photo from Canon Remote.

    Expected JSON:
      {
        "path": "/photopipeline/fotos/...jpg",
        "name": "filename.jpg"   # optional
      }

    The file is only queued for background handling for now.
    """
    payload = request.get_json(silent=True) or {}
    raw_path = str(payload.get("path", "")).strip()
    name = payload.get("name")

    if not raw_path:
        return jsonify({"error": "missing 'path' field"}), 400

    p = Path(raw_path)

    # If Canon sends a relative path, treat it as relative to FOTOS_DIR
    if not p.is_absolute():
        p = FOTOS_DIR / p
    full_path = str(p)

    if not p.is_file():
        return jsonify({"error": f"file does not exist: {full_path}"}), 400

    _new_image_queue.put(full_path)
    app.logger.info(
        "[/api/new-image] queued file %s (name=%s)",
        full_path,
        name,
    )

    return jsonify(
        {
            "status": "queued",
            "path": full_path,
            "name": name,
        }
    )


@app.route("/api/status", methods=["GET"])
def api_status():
    return jsonify(get_status())


@app.route("/api/harvest_faces", methods=["POST"])
def api_harvest_faces():
    payload = request.get_json(silent=True) or {}
    min_score = float(payload.get("min_score", MIN_DET_SCORE))
    min_size = int(payload.get("min_size", MIN_FACE_SIZE))

    try:
        meta = harvest_faces(
            detector=detector,
            min_score=min_score,
            min_size=min_size,
        )
        return jsonify(meta)
    except Exception as e:
        app.logger.exception("E in harvest_faces")
        return jsonify({"error": str(e)}), 500


@app.route("/api/build_faces", methods=["POST"])
def api_build_faces():
    payload = request.get_json(silent=True) or {}
    quality_filter = bool(payload.get("quality_filter", True))

    meta = build_faces_dataset(
        detector,
        quality_filter=quality_filter,
    )
    return jsonify(meta)


@app.route("/api/run_cluster", methods=["POST"])
def api_run_cluster():
    payload = request.get_json(silent=True) or {}
    thr = float(payload.get("threshold", 0.84))

    meta = cluster_fotos(
        detector,
        embedder,
        threshold=thr,
    )
    return jsonify(meta)


@app.route("/api/build_db", methods=["POST"])
def api_build_db():
    payload = request.get_json(silent=True) or {}
    threshold_hint = float(payload.get("threshold_hint", 0.7))

    db = build_db(
        embedder,
        threshold_hint=threshold_hint,
    )
    return jsonify(db)


@app.route("/api/build_db_manual", methods=["POST"])
def api_build_db_manual():
    payload = request.get_json(silent=True) or {}
    thr = float(payload.get("threshold_hint", 0.7))
    db = build_db_manual(embedder, threshold_hint=thr)
    return jsonify(db)


@app.route("/api/assign_from_db", methods=["POST"])
def api_assign_from_db():
    payload = request.get_json(silent=True) or {}
    thr = float(payload.get("threshold", 0.80))

    meta = assign_photos_from_db(
        detector,
        embedder,
        assign_threshold=thr,
    )
    return jsonify(meta)



@app.route("/api/recognize", methods=["POST"])
def api_recognize():
    if "file" not in request.files:
        return jsonify({"error": "missing file field"}), 400

    f = request.files["file"]
    data = f.read()
    if not data:
        return jsonify({"error": "empty file"}), 400

    buf = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({"error": "could not decode image"}), 400

    # Helper to parse floats safely from query string
    def _get_float_arg(name: str, default: float) -> float:
        raw = (request.args.get(name) or "").strip()
        if not raw:
            return default
        try:
            return float(raw)
        except ValueError:
            return default

    # This threshold controls how aggressive recognize_image is internally.
    thr = _get_float_arg("thr", 0.7)

    result = recognize_image(
        detector,
        embedder,
        img,
        threshold=thr,
    )

    # --- UI-level rule: show names ONLY for high scores ---
    accept_score = _get_float_arg("accept", 0.80)

    faces = result.get("faces", [])
    for fobj in faces:
        score = float(fobj.get("score", 0.0) or 0.0)
        label = fobj.get("best_label")

        if score < accept_score:
            # preserve for debug if you ever curl the API manually
            fobj["best_label_debug"] = label
            fobj["best_label"] = "Unknown"
            fobj["verdict_debug"] = fobj.get("verdict")
            fobj["verdict"] = "unknown"
        # else: leave label and verdict as-is (likely "match" or "accept")

    result["faces"] = faces
    return jsonify(result)





# ---------------------------------------------------------------------
# API: Clusters viewer
# ---------------------------------------------------------------------

@app.route("/api/clusters", methods=["GET"])
def api_clusters():
    mode = request.args.get("mode", "supervised").strip().lower()
    if mode not in ("auto", "supervised"):
        mode = "supervised"

    root = CLUSTERS_DIR if mode == "auto" else SUPER_CLUSTERS_DIR

    clusters: List[Dict[str, Any]] = []
    if root.exists():
        for d in sorted(root.iterdir()):
            if not d.is_dir():
                continue
            name = d.name
            if name.startswith("."):
                continue

            cnt = 0
            for p in d.iterdir():
                if (
                    p.is_file()
                    and p.suffix in IMAGE_EXTS
                    and not p.name.startswith("_")
                ):
                    cnt += 1

            clusters.append({"name": name, "images_count": cnt})

    return jsonify({"mode": mode, "clusters": clusters})


@app.route("/api/cluster_images", methods=["GET"])
def api_cluster_images():
    mode = request.args.get("mode", "supervised").strip().lower()
    cluster = request.args.get("cluster", "").strip()

    if not cluster:
        return jsonify({"error": "missing cluster"}), 400
    if mode not in ("auto", "supervised"):
        mode = "supervised"

    root = CLUSTERS_DIR if mode == "auto" else SUPER_CLUSTERS_DIR
    cdir = root / cluster
    if not cdir.is_dir():
        return jsonify(
            {"error": f"cluster '{cluster}' not found", "mode": mode}
        ), 404

    images = []
    for p in sorted(cdir.iterdir()):
        if (
            p.is_file()
            and p.suffix in IMAGE_EXTS
            and not p.name.startswith("_")
        ):
            if mode == "auto":
                url = f"/face_clusters/{cluster}/{p.name}"
            else:
                url = f"/face_clusters_supervised/{cluster}/{p.name}"
            images.append({"name": p.name, "url": url})

    return jsonify({"mode": mode, "cluster": cluster, "images": images})


def _refresh_cluster_thumb(root_dir: Path, cluster_name: str) -> None:
    """
    Rebuild _cluster_thumb.jpg for a given cluster after photos moved.

    - Uses detector.detect_best on the first real image in the folder.
    - Skips files starting with '_' (so it won't pick the previous thumb).
    """
    cdir = root_dir / cluster_name
    if not cdir.is_dir():
        return

    thumb_path = cdir / "_cluster_thumb.jpg"
    candidates = [
        p
        for p in sorted(cdir.iterdir())
        if p.is_file()
        and p.suffix in IMAGE_EXTS
        and not p.name.startswith("_")
    ]
    if not candidates:
        if thumb_path.is_file():
            try:
                thumb_path.unlink()
            except Exception:
                pass
        return

    img_path = candidates[0]
    img = cv2.imread(str(img_path))
    if img is None:
        return

    det = detector.detect_best(img)
    if det is not None:
        roi = det.get("roi")
        thumb = _crop_thumb(img, roi)
    else:
        # fallback: center crop
        h, w = img.shape[:2]
        side = min(h, w)
        cx, cy = w // 2, h // 2
        x1 = max(0, cx - side // 2)
        y1 = max(0, cy - side // 2)
        x2 = x1 + side
        y2 = y1 + side
        thumb = _crop_thumb(img, ((x1, y1), (x2, y2)))

    cv2.imwrite(str(thumb_path), thumb)


@app.route("/api/reassign_cluster_images", methods=["POST"])
def api_reassign_cluster_images():
    payload = request.get_json(silent=True) or {}

    mode = str(payload.get("mode", "supervised")).strip().lower()
    if mode not in ("auto", "supervised"):
        mode = "supervised"

    from_cluster = str(payload.get("from_cluster", "")).strip()
    to_cluster = str(payload.get("to_cluster", "")).strip()
    filenames = payload.get("filenames") or []

    if not from_cluster or not to_cluster:
        return jsonify({"error": "from_cluster and to_cluster are required"}), 400
    if not filenames:
        return jsonify({"error": "filenames list is empty"}), 400

    root = CLUSTERS_DIR if mode == "auto" else SUPER_CLUSTERS_DIR
    src_dir = root / from_cluster
    dst_dir = root / to_cluster

    if not src_dir.is_dir():
        return jsonify({"error": f"source cluster '{from_cluster}' not found"}), 404

    try:
        dst_dir.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        return jsonify(
            {"error": f"failed to create target cluster '{to_cluster}': {e}"}
        ), 500

    moved = []
    errors = []

    for fname in filenames:
        fname = str(fname).strip()
        if not fname:
            continue

        src = src_dir / fname
        if not src.is_file():
            errors.append(
                {"filename": fname, "error": "not found in source cluster"}
            )
            continue

        dst = dst_dir / fname
        if dst.exists():
            stem = dst.stem
            suffix = dst.suffix
            i = 1
            while True:
                cand = dst_dir / f"{stem}_{i}{suffix}"
                if not cand.exists():
                    dst = cand
                    break
                i += 1

        try:
            src.rename(dst)
            moved.append({"src": fname, "dst": dst.name})
        except Exception as e:
            errors.append({"filename": fname, "error": str(e)})

    # refresh thumbnails so they stay visually correct
    try:
        _refresh_cluster_thumb(root, from_cluster)
        _refresh_cluster_thumb(root, to_cluster)
    except Exception as e:
        app.logger.exception("Failed to refresh cluster thumbs: %s", e)

    return jsonify(
        {
            "ok": True,
            "mode": mode,
            "from_cluster": from_cluster,
            "to_cluster": to_cluster,
            "moved": moved,
            "errors": errors,
        }
    )


# ---------------------------------------------------------------------
# API: NPU load
# ---------------------------------------------------------------------

@app.route("/api/npu_load", methods=["GET"])
def api_npu_load():
    """
    Read current NPU load from /sys/kernel/debug/rknpu/load.

    Example line on your board:
      "NPU load: Core0: 6%, Core1: 0%, Core2: 0%,"

    We parse all percentages and report the max core load as `percent`.
    """
    path = "/sys/kernel/debug/rknpu/load"
    raw = None

    # 1) Try plain read
    try:
        with open(path, "r") as f:
            raw = f.read().strip()
    except PermissionError:
        # 2) Fallback: sudo cat (passwordless)
        try:
            out = subprocess.check_output(
                ["sudo", "-n", "cat", path],
                stderr=subprocess.STDOUT,
                text=True,
            )
            raw = out.strip()
        except subprocess.CalledProcessError as e:
            return jsonify(
                {
                    "error": f"sudo failed: {e.output.strip()}",
                    "path": path,
                }
            ), 500
    except Exception as e:
        return jsonify({"error": str(e), "path": path}), 500

    if raw is None:
        return jsonify({"error": "no data", "path": path}), 500

    # Grab all "NN%" occurrences, e.g. ["6", "0", "0"]
    percent = None
    matches = re.findall(r"(\d+)\s*%", raw)
    if matches:
        cores = [int(x) for x in matches]
        percent = max(cores)          # show busiest core
    else:
        # Fallback: first plain integer, if format ever changes
        m = re.search(r"(\d+)", raw)
        percent = int(m.group(1)) if m else None
        cores = [percent] if percent is not None else []

    return jsonify(
        {
            "raw": raw,
            "percent": percent,
            "path": path,
            "cores": cores,   # optional extra info (UI ignores this for now)
        }
    )


# ---------------------------------------------------------------------
# ENTRYPOINT
# ---------------------------------------------------------------------

if __name__ == "__main__":
    # Allow NPU polling in parallel with long-running jobs
    app.run(host="0.0.0.0", port=8091, debug=False, threaded=True)
    # or simply: app.run(host="0.0.0.0", port=8091, debug=False)

