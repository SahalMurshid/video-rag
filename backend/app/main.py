from fastapi import FastAPI, UploadFile, File, BackgroundTasks, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import uuid
import os
import shutil

from app.core.config import settings
from app.schemas.rag import QueryInput, QueryResponse, StatusResponse
from app.services.video_service import extract_video_frames
from app.services.vector_service import vector_store
from app.services.llm_service import llm_service
from app.services.audio_service import AudioTranscriber

app = FastAPI(title="Production Video RAG Engine")

# Initialize Whisper model on startup
audio_transcriber = AudioTranscriber(model_size="base")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs(settings.FRAME_BASE_DIR, exist_ok=True)
app.mount("/extracted_frames", StaticFiles(directory=settings.FRAME_BASE_DIR), name="extracted_frames")

PIPELINE_TRACKER = {}

def async_pipeline_executor(video_id: str, video_path: str, output_dir: str):
    try:
        # Step 1: Extract visual frames
        PIPELINE_TRACKER[video_id] = {"status": "PROCESSING", "progress": 0.2, "message": "Extracting visual frames."}
        extract_video_frames(video_path, output_dir)

        # Step 2: Extract & transcribe audio track using Whisper
        PIPELINE_TRACKER[video_id] = {"status": "PROCESSING", "progress": 0.6, "message": "Transcribing audio track..."}
        transcript_segments = audio_transcriber.transcribe_video(video_path)

        # Step 3: Index transcripts into Vector Store if segments exist
        if transcript_segments and hasattr(vector_store, "add_audio_transcripts"):
            vector_store.add_audio_transcripts(video_id, transcript_segments)

        PIPELINE_TRACKER[video_id] = {"status": "COMPLETE", "progress": 1.0, "message": "Video indexed inside ChromaDB."}
    except Exception as e:
        PIPELINE_TRACKER[video_id] = {"status": "FAILED", "progress": 0.0, "message": str(e)}
    finally:
        # Cleanup temporary uploaded file before deletion
        if os.path.exists(video_path):
            os.remove(video_path)

@app.post("/upload_video/", status_code=status.HTTP_201_CREATED)
async def upload_video(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    video_id = str(uuid.uuid4())
    output_dir = os.path.join(settings.FRAME_BASE_DIR, video_id)
    os.makedirs(output_dir, exist_ok=True)
    
    temp_video_path = os.path.join(output_dir, f"input_{video_id}{os.path.splitext(file.filename)[1]}")
    with open(temp_video_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    PIPELINE_TRACKER[video_id] = {"status": "QUEUED", "progress": 0.0, "message": "Added to background queue."}
    background_tasks.add_task(async_pipeline_executor, video_id, temp_video_path, output_dir)
    return {"video_id": video_id, "status": "QUEUED"}

@app.get("/status/{video_id}", response_model=StatusResponse)
async def get_status(video_id: str):
    state = PIPELINE_TRACKER.get(video_id, {"status": "UNKNOWN", "progress": 0.0, "message": "Not found."})
    return StatusResponse(video_id=video_id, **state)

@app.post("/query_video/", response_model=QueryResponse)
async def query_video(payload: QueryInput):
    # 1. Search ChromaDB for relevant context frames
    context_matches = vector_store.retrieve_relevant_context(payload.query, payload.video_id, top_k=3)
    
    # THE DEBUG LINE: Print exactly what ChromaDB found
    print("\n" + "="*50)
    print(f"DEBUG - USER QUERY: {payload.query}")
    print(f"DEBUG - RETRIEVED CONTEXT: {context_matches}")
    print("="*50 + "\n")
    
    if not context_matches:
        return QueryResponse(answer="No matching video frames or audio transcripts found.", context_timestamps=[], context_files=[], model_used="LLaVA 1.5 - 7B Quantized")
        
    context_matches = sorted(context_matches, key=lambda x: x.get('timestamp_sec', 0))  
      
    # 2. Synthesize answer using LLaVA local engine
    answer = llm_service.synthesize_answer(payload.query, context_matches)
    
    # Filter visual matches specifically for UI thumbnail rendering
    visual_matches = [m for m in context_matches if m.get('content_type') == 'visual_frame' or 'frame_path' in m]
    
    timestamps = [m['timestamp_sec'] for m in visual_matches]
    files = [m['frame_path'] for m in visual_matches]
    
    return QueryResponse(
        answer=answer,
        context_timestamps=timestamps,
        context_files=files,
        model_used="LLaVA 1.5 - 7B Quantized"
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=False)