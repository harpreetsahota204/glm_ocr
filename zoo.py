"""GLM-OCR FiftyOne Zoo Model Implementation.

This module implements the GLM-OCR model as a FiftyOne zoo model with
efficient batching support via SupportsGetItem and TorchModelMixin.

Usage:
    import fiftyone as fo
    from glm_ocr import load_model
    
    model = load_model(operation="text")
    dataset.apply_model(model, label_field="ocr_text", batch_size=8)
"""

import logging
from typing import List, Optional

from PIL import Image
import numpy as np
import torch

import fiftyone as fo
from fiftyone import Model
from fiftyone.core.models import SupportsGetItem, TorchModelMixin
from fiftyone.utils.torch import GetItem

from transformers import AutoProcessor, AutoModelForImageTextToText

logger = logging.getLogger(__name__)


# Operation prompts that determine the extraction type
OPERATIONS = {
    "text": {
        "prompt": "Text Recognition:",
        "description": "General text recognition/OCR"
    },
    "formula": {
        "prompt": "Formula Recognition:",
        "description": "Mathematical formula recognition (LaTeX output)"
    },
    "table": {
        "prompt": "Table Recognition:",
        "description": "Table structure recognition (HTML/Markdown output)"
    },
    "custom": {
        "prompt": None,  # User provides custom prompt
        "description": "Custom prompt for structured extraction"
    }
}


def get_device():
    """Get the best available device."""
    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class GLMOCRGetItem(GetItem):
    """GetItem transform for batching GLM-OCR inference.
    
    Loads images as PIL Images for processing by the model.
    """
    
    @property
    def required_keys(self):
        """Fields required from each sample."""
        return ["filepath"]
    
    def __call__(self, sample_dict):
        """Load and return PIL Image.
        
        Args:
            sample_dict: Dictionary with 'filepath' key
            
        Returns:
            PIL.Image: RGB image loaded from filepath
        """
        filepath = sample_dict["filepath"]
        image = Image.open(filepath).convert("RGB")
        return image


class GLMOCR(Model, SupportsGetItem, TorchModelMixin):
    """FiftyOne model for GLM-OCR document understanding with batching support.
    
    Supports multiple operation modes:
    - text: General text recognition/OCR
    - formula: Mathematical formula recognition (LaTeX output)
    - table: Table structure recognition
    - custom: Custom prompts for structured extraction (e.g., JSON schema)
    
    Args:
        model_path: HuggingFace model ID or local path (default: "zai-org/GLM-OCR")
        operation: Operation type - "text", "formula", "table", or "custom" (default: "text")
        custom_prompt: Custom prompt string when operation="custom"
        batch_size: Batch size for inference (default: 8)
        max_new_tokens: Maximum tokens to generate (default: 8192)
    
    Example:
        # Basic text recognition
        model = GLMOCR(operation="text")
        dataset.apply_model(model, label_field="ocr_text", batch_size=8)
        
        # Formula recognition
        model = GLMOCR(operation="formula")
        dataset.apply_model(model, label_field="formulas", batch_size=8)
        
        # Custom structured extraction
        json_prompt = '''请按下列JSON格式输出图中信息:
        {
            "id_number": "",
            "name": "",
            "date_of_birth": ""
        }'''
        model = GLMOCR(operation="custom", custom_prompt=json_prompt)
        dataset.apply_model(model, label_field="structured_data", batch_size=4)
    """
    
    def __init__(
        self,
        model_path: str = "zai-org/GLM-OCR",
        operation: str = "text",
        custom_prompt: Optional[str] = None,
        batch_size: int = 8,
        max_new_tokens: int = 8192,
        **kwargs
    ):
        SupportsGetItem.__init__(self)
        
        self.model_path = model_path
        self._operation = operation
        self._custom_prompt = custom_prompt
        self._batch_size = batch_size
        self._max_new_tokens = max_new_tokens
        self._preprocess = False  # Preprocessing happens in GetItem
        
        # Validate operation
        if operation not in OPERATIONS:
            raise ValueError(
                f"operation must be one of {list(OPERATIONS.keys())}, got '{operation}'"
            )
        
        # Validate custom prompt
        if operation == "custom" and not custom_prompt:
            raise ValueError(
                "custom_prompt is required when operation='custom'"
            )
        
        # Device setup
        self.device = get_device()
        logger.info(f"Using device: {self.device}")
        
        # Load processor and model
        logger.info(f"Loading GLM-OCR from {model_path}")
        
        self.processor = AutoProcessor.from_pretrained(model_path)
        
        # Set left padding for correct batch generation with decoder-only models
        # Right-padding causes incorrect generation as the model generates left-to-right
        self.processor.tokenizer.padding_side = "left"
        
        self.model = AutoModelForImageTextToText.from_pretrained(
            pretrained_model_name_or_path=model_path,
            torch_dtype="auto",
        )
        self.model = self.model.to(self.device).eval()
        
        logger.info(f"GLM-OCR loaded successfully (operation={operation}, batch_size={batch_size})")
    
    def __enter__(self):
        return self
    
    def __exit__(self, *args):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()
        return False
    
    # =========================================================================
    # Required Properties from Model
    # =========================================================================
    
    @property
    def media_type(self):
        """The media type processed by this model."""
        return "image"
    
    @property
    def preprocess(self):
        """Whether preprocessing should be applied.
        
        For SupportsGetItem models, preprocessing is handled by the GetItem
        transform, so this should be False when using the DataLoader path.
        """
        return self._preprocess
    
    @preprocess.setter
    def preprocess(self, value):
        """Set preprocessing flag."""
        self._preprocess = value
    
    @property
    def ragged_batches(self):
        """Whether this model supports batches with varying sizes.
        
        Returns False to enable batching with batch_size > 1.
        GLM-OCR handles variable-size PIL Images internally.
        """
        return False
    
    @property
    def transforms(self):
        """The preprocessing transforms applied to inputs.
        
        For SupportsGetItem models, preprocessing happens in the GetItem
        transform, so this returns None.
        """
        return None
    
    # =========================================================================
    # Required Properties from TorchModelMixin
    # =========================================================================
    
    @property
    def has_collate_fn(self):
        """Whether this model provides a custom collate function.
        
        Returns True since we need custom collation for variable-size images.
        """
        return True
    
    @property
    def collate_fn(self):
        """Custom collate function for the DataLoader.
        
        Returns batches as lists of PIL Images without stacking,
        since we handle variable-size images in predict_all.
        """
        @staticmethod
        def identity_collate(batch):
            """Return batch as-is (list of PIL Images)."""
            return batch
        
        return identity_collate
    
    # =========================================================================
    # Required Methods from SupportsGetItem
    # =========================================================================
    
    def build_get_item(self, field_mapping=None):
        """Build the GetItem transform for batching.
        
        Args:
            field_mapping: Optional field mapping dict
            
        Returns:
            GLMOCRGetItem: GetItem instance for loading images
        """
        return GLMOCRGetItem(field_mapping=field_mapping)
    
    # =========================================================================
    # Operation Configuration
    # =========================================================================
    
    @property
    def operation(self):
        """Current operation mode."""
        return self._operation
    
    @operation.setter
    def operation(self, value):
        """Change operation mode at runtime."""
        if value not in OPERATIONS:
            raise ValueError(
                f"operation must be one of {list(OPERATIONS.keys())}, got '{value}'"
            )
        self._operation = value
        logger.info(f"Operation changed to: {value}")
    
    @property
    def custom_prompt(self):
        """Current custom prompt."""
        return self._custom_prompt
    
    @custom_prompt.setter
    def custom_prompt(self, value):
        """Set custom prompt."""
        self._custom_prompt = value
        if value:
            logger.info(f"Custom prompt set: {value[:50]}...")
    
    @property
    def batch_size(self):
        """Current batch size."""
        return self._batch_size
    
    @batch_size.setter
    def batch_size(self, value):
        """Change batch size at runtime."""
        self._batch_size = value
        logger.info(f"Batch size changed to: {value}")
    
    @property
    def max_new_tokens(self):
        """Maximum tokens to generate."""
        return self._max_new_tokens
    
    @max_new_tokens.setter
    def max_new_tokens(self, value):
        """Set maximum tokens to generate."""
        self._max_new_tokens = value
        logger.info(f"Max new tokens changed to: {value}")
    
    # =========================================================================
    # Helper Methods
    # =========================================================================
    
    def get_item(self):
        """Return the GetItem transform for batching support.
        
        Returns:
            GLMOCRGetItem: GetItem instance for loading images
        """
        return GLMOCRGetItem()
    
    def _get_prompt(self) -> str:
        """Get the prompt string for the current operation.
        
        Returns:
            str: The prompt to use for inference
        """
        if self._operation == "custom":
            return self._custom_prompt
        return OPERATIONS[self._operation]["prompt"]
    
    def _build_conversation(self, image: Image.Image) -> list:
        """Build conversation for a single image.
        
        Args:
            image: PIL Image to process
            
        Returns:
            Conversation list in the expected format
        """
        prompt = self._get_prompt()
        
        if self._operation == "custom":
            # Custom prompt as system message for structured extraction
            return [
                {
                    "role": "system",
                    "content": prompt
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image}
                    ],
                }
            ]
        else:
            # Standard operations with prompt in user message
            return [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt}
                    ],
                }
            ]
    
    def _process_single(self, image: Image.Image) -> str:
        """Process a single image through the model.
        
        Args:
            image: PIL Image to process
            
        Returns:
            str: Generated text output
        """
        conversation = self._build_conversation(image)
        
        inputs = self.processor.apply_chat_template(
            conversation,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )
        
        # Remove token_type_ids if present (not used by this model)
        inputs.pop("token_type_ids", None)
        
        # Move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self._max_new_tokens
            )
        
        # Decode only the generated tokens (exclude input tokens)
        output_text = self.processor.decode(
            generated_ids[0, inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        )
        
        return output_text.strip()
    
    def _process_batch(self, images: List[Image.Image]) -> List[str]:
        """Process a batch of images through the model.
        
        Uses left-padding for batched generation (set on processor.tokenizer).
        
        Args:
            images: List of PIL Images to process
            
        Returns:
            List[str]: Generated text outputs, one per image
        """
        # Build conversations for all images
        conversations = [self._build_conversation(img) for img in images]
        
        # Process all conversations with padding
        batch_inputs = self.processor.apply_chat_template(
            conversations,
            tokenize=True,
            add_generation_prompt=True,
            padding=True,
            return_dict=True,
            return_tensors="pt"
        )
        
        # Remove token_type_ids if present
        batch_inputs.pop("token_type_ids", None)
        
        # Move to device
        batch_inputs = {k: v.to(self.device) for k, v in batch_inputs.items()}
        
        with torch.no_grad():
            output_ids = self.model.generate(
                **batch_inputs,
                max_new_tokens=self._max_new_tokens
            )
        
        # Decode each output (skip input tokens)
        results = []
        input_length = batch_inputs["input_ids"].shape[1]
        
        for i in range(len(images)):
            generated_ids = output_ids[i, input_length:]
            text = self.processor.decode(generated_ids, skip_special_tokens=True)
            results.append(text.strip())
        
        return results
    
    # =========================================================================
    # Required Methods from Model
    # =========================================================================
    
    def predict(self, image, sample=None):
        """Process a single image with GLM-OCR.
        
        For batch processing, use predict_all() or dataset.apply_model() which
        will automatically use batching via the GetItem interface.
        
        Args:
            image: PIL Image or numpy array to process
            sample: FiftyOne sample (optional, for compatibility)
        
        Returns:
            str: Extracted text based on the current operation
        """
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        return self._process_single(image)
    
    def predict_all(self, images, preprocess=None):
        """Batch prediction for multiple images.
        
        This method enables efficient batching when using dataset.apply_model().
        
        Args:
            images: List of PIL Images (from GetItem) or numpy arrays
            preprocess: If True, convert numpy to PIL. If None, uses self.preprocess.
        
        Returns:
            List[str]: Extracted text for each image
        """
        # Use instance preprocess flag if not specified
        if preprocess is None:
            preprocess = self._preprocess
        
        # Preprocess if needed (convert numpy to PIL)
        if preprocess:
            pil_images = []
            for img in images:
                if isinstance(img, np.ndarray):
                    img = Image.fromarray(img)
                elif not isinstance(img, Image.Image):
                    raise ValueError(f"Expected PIL Image or numpy array, got {type(img)}")
                pil_images.append(img)
            images = pil_images
        else:
            # Images should already be PIL Images from GetItem
            if images and not isinstance(images[0], Image.Image):
                raise ValueError(
                    f"When preprocess=False, images must be PIL Images. "
                    f"Got {type(images[0]) if images else 'empty list'}"
                )
        
        return self._process_batch(images)
