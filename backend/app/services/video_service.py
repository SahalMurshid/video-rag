import os
import cv2
from app.services.vector_service import vector_store

def extract_video_frames(video_path: str, output_dir: str, target_fps: int = 1):
    """Asynchronously splits incoming video streams into precise keyframes and logs to ChromaDB."""
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Source file target missing: {video_path}")
        
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        fps = 24
        
    # Calculate the exact sampling offset window
    frame_interval = max(1, int(fps / target_fps))
    
    frame_count = 0
    saved_index = 0
    
    print(f"Processing video at stream pace {fps} FPS. Sampling every {frame_interval} frames.")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
            
        if frame_count % frame_interval == 0:
            timestamp_sec = frame_count / fps
            frame_filename = f"frame_{saved_index:04d}.jpg"
            target_path = os.path.join(output_dir, frame_filename)
            
            # Save the raw picture frame to disk storage
            cv2.imwrite(target_path, frame)
            
            # Map the record straight to our RAG database registry
            video_id = os.path.basename(output_dir)
            vector_store.index_frame_metadata(
                video_id=video_id,
                frame_index=saved_index,
                frame_path=target_path,
                timestamp=timestamp_sec
            )
            saved_index += 1
            
        frame_count += 1
        
    cap.release()
    print(f"Ingestion complete. Stored and indexed {saved_index} structural RAG frames.")