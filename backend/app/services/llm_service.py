import torch
import os
from transformers import AutoProcessor, LlavaForConditionalGeneration, BitsAndBytesConfig
from PIL import Image

class LocalMultimodalRAG:
    def __init__(self):
        print("Allocating tensors and loading LLaVA 7B into VRAM (4-bit Quantized)...")
        self.model_id = "llava-hf/llava-1.5-7b-hf"
        
        try:
            # 1. 4-bit NF4 Quantization config for 8GB VRAM
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4"
            )
            
            # 2. Processor & Model Initialization
            self.processor = AutoProcessor.from_pretrained(self.model_id)
            self.model = LlavaForConditionalGeneration.from_pretrained(
                self.model_id, 
                quantization_config=quantization_config,
                device_map="auto"
            )
            print("LLaVA 7B active and listening on GPU.")
        except Exception as e:
            self.init_error = str(e)
            print(f"CRITICAL VLM INITIALIZATION FAILURE: {e}")

    def _create_temporal_filmstrip(self, image_paths: list) -> Image.Image:
        """
        Stitches frames horizontally into a clean, left-to-right chronological filmstrip.
        VLM spatial attention performs significantly better on horizontal image sequences.
        """
        valid_images = [Image.open(p).convert("RGB") for p in image_paths if os.path.exists(p)]
        if not valid_images:
            return None
        
        # Side-by-side horizontal filmstrip for all video aspect ratios
        widths, heights = zip(*(i.size for i in valid_images))
        total_width = sum(widths)
        max_height = max(heights)
        
        composite = Image.new('RGB', (total_width, max_height))
        
        x_offset = 0
        for im in valid_images:
            composite.paste(im, (x_offset, 0))
            x_offset += im.size[0]
            
        # Resize to maintain aspect ratio within LLaVA's optimal resolution limits
        composite.thumbnail((1920, 1080))
        return composite

    def synthesize_answer(self, query: str, context_documents: list) -> str:
        if not context_documents:
            return "The vector database could not locate any relevant temporal context."

        # Separate and sort visual frames and audio transcripts chronologically
        visual_docs = [doc for doc in context_documents if doc.get('content_type') == 'visual_frame' or 'frame_path' in doc]
        audio_docs = [doc for doc in context_documents if doc.get('content_type') == 'audio_transcript' or 'text' in doc]

        visual_docs = sorted(visual_docs, key=lambda x: x.get('timestamp_sec', 0.0))
        audio_docs = sorted(audio_docs, key=lambda x: x.get('timestamp_sec', 0.0))

        # 1. Process Visual Frames
        paths = [meta.get('frame_path') for meta in visual_docs]
        valid_paths = [p for p in paths if p and os.path.exists(p)]
        visual_context = self._create_temporal_filmstrip(valid_paths) if valid_paths else None

        # 2. Process Audio Transcript Context
        if audio_docs:
            transcript_lines = [f"- [{doc.get('timestamp_sec', 0.0):.1f}s]: \"{doc.get('text')}\"" for doc in audio_docs if doc.get('text')]
            audio_context_str = "\n".join(transcript_lines)
        else:
            audio_context_str = "No relevant spoken audio transcripts retrieved."

        # 3. Build Dual-Modality Prompt (Dynamically handles presence/absence of images)
        if visual_context is not None:
            image_prompt_prefix = "USER: <image>\n"
            visual_instruction = "The image provided is a chronological filmstrip containing video frames stitched from LEFT TO RIGHT (Frame 1 -> Frame 2 -> Frame 3).\n"
        else:
            image_prompt_prefix = "USER: "
            visual_instruction = "No visual frames were retrieved. Rely strictly on the audio transcript snippets.\n"

        engineered_prompt = (
            f"{image_prompt_prefix}"
            f"You are an AI video analyst examining a video clip.\n"
            f"{visual_instruction}\n"
            f"SPOKEN AUDIO TRANSCRIPT SNIPPETS:\n{audio_context_str}\n\n"
            f"QUESTION: {query}\n\n"
            f"INSTRUCTION: Synthesize an accurate, concise answer using BOTH the visual sequence and audio transcript snippets above. "
            f"Describe the progression of events accurately.\n"
            f"ASSISTANT:"
        )

        try:
            # Process inputs
            if visual_context is not None:
                inputs = self.processor(text=engineered_prompt, images=visual_context, return_tensors="pt").to("cuda")
            else:
                inputs = self.processor(text=engineered_prompt, return_tensors="pt").to("cuda")

            # Generate output with low temperature for factual precision
            generate_ids = self.model.generate(
                **inputs, 
                max_new_tokens=250,
                do_sample=True,
                temperature=0.1,
                repetition_penalty=1.1
            )
            
            answer = self.processor.batch_decode(
                generate_ids[:, inputs['input_ids'].shape[1]:], 
                skip_special_tokens=True
            )[0]
            
            return answer.strip()
        except Exception as e:
            import traceback
            return f"PyTorch Inference Failure: {str(e)} \n {traceback.format_exc()}"

# Instantiate the heavy engine
llm_service = LocalMultimodalRAG()