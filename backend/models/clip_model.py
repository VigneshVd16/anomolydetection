"""
CLIP-based Vision-Language Model for Anomaly Detection
Uses OpenAI CLIP for zero-shot classification of surveillance frames
"""

import importlib
try:
    import torch
except Exception:
    torch = None
# Dynamically load CLIP if available to avoid import-time failures in CI/envs
try:
    clip = importlib.import_module("clip")
except Exception:  # pragma: no cover - optional dependency
    clip = None
import numpy as np
try:
    from PIL import Image
except Exception:
    Image = None
from typing import List, Dict, Tuple, Any
from config import CLIP_MODEL, DEVICE, ANOMALY_PROMPTS


class CLIPAnomalyDetector:
    """
    CLIP-based detector for identifying anomalies using vision-language alignment.
    Provides zero-shot classification without task-specific training.
    Falls back to a dummy detector when CLIP is not available.
    """

    def __init__(self):
        """Initialize CLIP model and precompute text embeddings"""
        print(f"Loading CLIP model: {CLIP_MODEL} on {DEVICE}")
        self.device = DEVICE
        if clip is None or torch is None or Image is None:
            print("CLIP library not available; using dummy CLIP detector (no semantic scores)")
            self.model = None
            self.preprocess = lambda img: img
            self.text_embeddings = {k: None for k in ANOMALY_PROMPTS.keys()}
            return
        self.model, self.preprocess = clip.load(CLIP_MODEL, device=DEVICE)
        self.device = DEVICE

        # Precompute text embeddings for all anomaly categories
        self.text_embeddings = {}
        self._precompute_text_embeddings()

        print("CLIP model loaded successfully")
    
    def _precompute_text_embeddings(self):
        """Precompute and cache text embeddings for efficiency"""
        with torch.no_grad():
            for category, prompts in ANOMALY_PROMPTS.items():
                # Tokenize all prompts for this category
                tokens = clip.tokenize(prompts).to(self.device)
                
                # Get embeddings
                embeddings = self.model.encode_text(tokens)
                
                # Average the embeddings for each category
                avg_embedding = embeddings.mean(dim=0)
                avg_embedding = avg_embedding / avg_embedding.norm()
                
                self.text_embeddings[category] = avg_embedding
    
    def preprocess_frame(self, frame: np.ndarray) -> Any:
        """
        Preprocess a single frame for CLIP input
        
        Args:
            frame: OpenCV BGR frame (numpy array)
            
        Returns:
            Preprocessed tensor ready for CLIP
        """
        # Convert BGR to RGB
        rgb_frame = frame[:, :, ::-1]
        
        # Convert to PIL Image
        pil_image = Image.fromarray(rgb_frame)
        
        # Apply CLIP preprocessing
        return self.preprocess(pil_image)
    
    def detect_single(self, frame: np.ndarray) -> Dict[str, float]:
        """
        Detect anomaly scores for a single frame
        
        Args:
            frame: OpenCV BGR frame
            
        Returns:
            Dictionary of category -> confidence score
        """
        # If CLIP is not initialized, return safe default probabilities
        if self.model is None:
            # Favor 'normal' if present
            return {k: (1.0 if k == 'normal' else 0.0) for k in ANOMALY_PROMPTS.keys()}

        # Preprocess frame
        image_input = self.preprocess_frame(frame).unsqueeze(0).to(self.device)

        # Get image embedding
        with torch.no_grad():
            image_embedding = self.model.encode_image(image_input)
            image_embedding = image_embedding / image_embedding.norm()

        # Calculate similarity with each category
        scores = {}
        for category, text_embedding in self.text_embeddings.items():
            similarity = (image_embedding @ text_embedding.unsqueeze(1)).squeeze()
            scores[category] = float(similarity.cpu().numpy())

        # Convert to probabilities using softmax
        score_values = np.array(list(scores.values()))
        probabilities = np.exp(score_values * 100) / np.sum(np.exp(score_values * 100))

        return dict(zip(scores.keys(), probabilities))
    
    def detect_batch(self, frames: List[np.ndarray]) -> List[Dict[str, float]]:
        """
        Detect anomaly scores for a batch of frames
        
        Args:
            frames: List of OpenCV BGR frames
            
        Returns:
            List of score dictionaries for each frame
        """
        if not frames:
            return []

        # If CLIP is not initialized, return neutral scores for every frame
        if self.model is None:
            neutral = {k: (1.0 if k == 'normal' else 0.0) for k in ANOMALY_PROMPTS.keys()}
            return [neutral for _ in frames]

        # Preprocess all frames
        batch_tensors = torch.stack([
            self.preprocess_frame(frame) for frame in frames
        ]).to(self.device)

        # Get image embeddings
        with torch.no_grad():
            image_embeddings = self.model.encode_image(batch_tensors)
            image_embeddings = image_embeddings / image_embeddings.norm(dim=1, keepdim=True)

        # Stack text embeddings
        text_stack = torch.stack(list(self.text_embeddings.values()))
        categories = list(self.text_embeddings.keys())

        # Calculate similarities
        similarities = (image_embeddings @ text_stack.T).cpu().numpy()

        # Convert to probabilities
        results = []
        for sim in similarities:
            probs = np.exp(sim * 100) / np.sum(np.exp(sim * 100))
            results.append(dict(zip(categories, probs.tolist())))

        return results
    
    def get_top_anomaly(self, scores: Dict[str, float], 
                        exclude_normal: bool = True) -> Tuple[str, float]:
        """
        Get the highest scoring anomaly category
        
        Args:
            scores: Dictionary of category -> score
            exclude_normal: Whether to exclude 'normal' category
            
        Returns:
            Tuple of (category_name, confidence_score)
        """
        filtered_scores = {
            k: v for k, v in scores.items() 
            if not (exclude_normal and k == 'normal')
        }
        
        if not filtered_scores:
            return ('normal', scores.get('normal', 0.0))
        
        top_category = max(filtered_scores, key=filtered_scores.get)
        return (top_category, filtered_scores[top_category])
    
    def explain_detection(self, frame: np.ndarray, 
                          category: str) -> Dict[str, any]:
        """
        Generate explanation for why a frame was classified as anomaly
        
        Args:
            frame: The detected frame
            category: The detected anomaly category
            
        Returns:
            Dictionary containing explanation details
        """
        scores = self.detect_single(frame)

        # If CLIP is unavailable, return a minimal explanation
        if self.model is None:
            return {
                "category": category,
                "overall_confidence": scores.get(category, 0.0),
                "top_matching_descriptions": [],
                "all_category_scores": scores,
                "explanation": f"CLIP unavailable: no visual explanation available for '{category}'"
            }

        # Get prompts that matched
        matching_prompts = ANOMALY_PROMPTS.get(category, [])

        # Calculate per-prompt scores
        prompt_scores = []
        with torch.no_grad():
            image_input = self.preprocess_frame(frame).unsqueeze(0).to(self.device)
            image_embedding = self.model.encode_image(image_input)
            image_embedding = image_embedding / image_embedding.norm()

            for prompt in matching_prompts:
                tokens = clip.tokenize([prompt]).to(self.device)
                text_embedding = self.model.encode_text(tokens)
                text_embedding = text_embedding / text_embedding.norm()

                similarity = float((image_embedding @ text_embedding.T).cpu().numpy())
                prompt_scores.append({
                    "prompt": prompt,
                    "similarity": similarity
                })

        # Sort by similarity
        prompt_scores.sort(key=lambda x: x['similarity'], reverse=True)

        return {
            "category": category,
            "overall_confidence": scores[category],
            "top_matching_descriptions": prompt_scores[:3],
            "all_category_scores": scores,
            "explanation": f"The frame shows visual patterns consistent with '{category}'. "
                          f"Top matching description: '{prompt_scores[0]['prompt']}'"
        }
