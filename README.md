# Local Multimodal Video RAG Engine

A hardware-accelerated, dual-modality Retrieval-Augmented Generation (RAG) pipeline designed to execute semantic queries against video files. This engine operates entirely locally, extracting and synchronizing visual frames and audio transcripts to synthesize context-aware answers using a quantized Vision-Language Model (VLM).

![System Walkthrough](demo.gif)

## Core Architecture

![System Architecture](RAG.png)

This platform bridges the gap between spatial visual data and sequential audio data, heavily optimized to run on consumer hardware (under 8GB VRAM) without relying on external cloud APIs.

* **Dual-Modality Ingestion:** Utilizes `ffmpeg` and local OpenAI Whisper models to extract visual frame sequences and timestamped audio transcripts simultaneously.
* **Semantic Vector Search:** Employs ChromaDB as a persistent local vector store, indexing both visual frame metadata and audio chunks into a unified cosine-distance search space.
* **Dynamic Temporal Filmstrips:** Programmatically stitches retrieved video frames into aspect-ratio-aware composite filmstrips, passing chronological visual context to the VLM.
* **4-Bit VLM Quantization:** Runs LLaVA 1.5 (7B parameters) locally via HuggingFace `transformers` and `bitsandbytes`, utilizing NF4 double quantization to fit heavy multimodal inference into strict memory limits.
* **Asynchronous API:** Built on FastAPI, handling video processing, tensor allocation, and inference via non-blocking background tasks.

## Technology Stack

* **Backend:** Python, FastAPI
* **AI/ML:** PyTorch, HuggingFace Transformers, BitsAndBytes
* **Models:** LLaVA 1.5 7B (Quantized), OpenAI Whisper (Base)
* **Vector Database:** ChromaDB
* **Media Processing:** FFmpeg, Pillow (PIL)

## Installation

### Prerequisites
* Python 3.10+
* NVIDIA GPU (Minimum 8GB VRAM recommended)
* CUDA Toolkit installed
* FFmpeg installed and added to system PATH

### Setup

1. Clone the repository:
   ```bash
   git clone [https://github.com/SahalMurshid/video-rag-platform.git](https://github.com/SahalMurshid/video-rag-platform.git)
   cd video-rag-platform
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

3. Install Python dependencies:
   ```bash
   pip install -r backend/requirements.txt
   ```

4. Verify FFmpeg installation:
   ```bash
   ffmpeg -version
   ```

## Usage

1. Start the FastAPI backend:
   ```bash
   cd backend
   python -m app.main
   ```
2. The API will initialize the quantized LLaVA model and Whisper engine. Wait for the `LLaVA 7B active and listening on GPU` confirmation in the terminal.
3. Serve the frontend UI (or connect your own client) and access the engine via `http://localhost:8000`.

## API Endpoints

* `POST /upload_video/`: Accepts a video file and triggers the asynchronous frame/audio extraction and ChromaDB indexing pipeline.
* `GET /status/{video_id}`: Returns the current processing state of the ingestion pipeline.
* `POST /query_video/`: Accepts a natural language query, retrieves the top-k multimodal context, and returns the synthesized VLM response alongside reference timestamps and frame paths.
