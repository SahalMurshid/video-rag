import os
import chromadb
from app.core.config import settings

class AdvancedVectorService:
    def __init__(self):
        # Establish a persistent local storage database block
        db_path = os.path.join(os.getcwd(), "chroma_db_storage")
        os.makedirs(db_path, exist_ok=True)
        
        self.client = chromadb.PersistentClient(path=db_path)
        # Create or fetch our video segment collection
        self.collection = self.client.get_or_create_collection(
            name="video_rag_manifest",
            metadata={"hnsw:space": "cosine"}
        )
        print("Persistent Production-Grade ChromaDB Vector Engine Active.")

    def index_frame_metadata(self, video_id: str, frame_index: int, frame_path: str, timestamp: float):
        """Indexes structured tracking keys inside the localized vector database."""
        document_id = f"{video_id}_frame_{frame_index}"
        
        self.collection.add(
            documents=[f"Video segment snapshot containing key details from frame sequence index {frame_index}"],
            metadatas=[{
                "video_id": video_id,
                "frame_path": frame_path.replace("\\", "/"),
                "timestamp_sec": float(timestamp),
                "frame_sequence": int(frame_index),
                "content_type": "visual_frame"
            }],
            ids=[document_id]
        )

    def add_audio_transcripts(self, video_id: str, transcript_segments: list):
        """
        Embeds and indexes audio transcript segments into ChromaDB for textual RAG search.
        """
        if not transcript_segments:
            return

        documents = []
        metadatas = []
        ids = []

        for idx, seg in enumerate(transcript_segments):
            documents.append(seg["text"])
            metadatas.append({
                "video_id": video_id,
                "timestamp_sec": float(seg["start"]),
                "timestamp_end": float(seg["end"]),
                "text": seg["text"],
                "content_type": "audio_transcript"
            })
            ids.append(f"{video_id}_audio_{idx}_{int(seg['start'])}")

        self.collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        print(f"Indexed {len(documents)} audio transcript segments into ChromaDB.")

    def retrieve_relevant_context(self, query: str, video_id: str, top_k: int = 3) -> list:
        """
        Executes a dual-modality query vector lookup retrieving BOTH relevant visual frames 
        and spoken audio transcript snippets for the specified video.
        """
        all_results = []

        # 1. Query for Audio Transcripts (Semantic text match)
        try:
            audio_query = self.collection.query(
                query_texts=[query],
                n_results=top_k,
                where={"$and": [{"video_id": video_id}, {"content_type": "audio_transcript"}]}
            )
            if audio_query and audio_query.get('metadatas') and len(audio_query['metadatas'][0]) > 0:
                for meta in audio_query['metadatas'][0]:
                    all_results.append(meta)
        except Exception as e:
            print(f"Audio query notice: {e}")

        # 2. Query for Visual Frames
        try:
            visual_query = self.collection.query(
                query_texts=[query],
                n_results=top_k,
                where={"$and": [{"video_id": video_id}, {"content_type": "visual_frame"}]}
            )
            if visual_query and visual_query.get('metadatas') and len(visual_query['metadatas'][0]) > 0:
                for meta in visual_query['metadatas'][0]:
                    all_results.append(meta)
        except Exception as e:
            print(f"Visual frame query notice: {e}")

        # Fallback query if $and syntax or content_type filter returned nothing
        if not all_results:
            fallback = self.collection.query(
                query_texts=[query],
                n_results=top_k,
                where={"video_id": video_id}
            )
            if fallback and fallback.get('metadatas') and len(fallback['metadatas'][0]) > 0:
                for meta in fallback['metadatas'][0]:
                    all_results.append(meta)

        return all_results

vector_store = AdvancedVectorService()