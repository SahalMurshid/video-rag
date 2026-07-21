from pydantic_settings import BaseSettings
import os

class Settings(BaseSettings):
    PROJECT_NAME: str = "Multimodal Video RAG Engine"
    
    # Core Constants
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "AIzaSyCwG-2Ex3Xvnjqd1qyZqLj_4ksuSb8q7rA")
    CHROMA_PERSIST_DIR: str = "chroma_db_storage"
    COLLECTION_NAME: str = "video_frames_index"
    GEMINI_MODEL: str = "gemini-2.5-flash"
    
    # Engine Directories
    VIDEO_UPLOAD_DIR: str = "uploaded_videos"
    FRAME_BASE_DIR: str = "extracted_frames"
    FPS_TARGET: int = 1

    class Config:
        case_sensitive = True

settings = Settings()