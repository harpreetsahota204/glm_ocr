"""GLM-OCR FiftyOne Zoo Model.

A vision-language model for document understanding with support for:
- Text recognition
- Formula recognition  
- Table recognition
- Custom structured extraction via JSON prompts
"""

from huggingface_hub import snapshot_download

from .zoo import GLMOCR


def download_model(model_name, model_path):
    """Download the GLM-OCR model from HuggingFace.
    
    Args:
        model_name: HuggingFace model ID (e.g., "zai-org/GLM-OCR")
        model_path: Local path to save the model
    """
    snapshot_download(repo_id=model_name, local_dir=model_path)


def load_model(model_name=None, model_path=None, **kwargs):
    """Load the GLM-OCR model.
    
    Args:
        model_name: Model name (for compatibility)
        model_path: Path to model files or HuggingFace model ID
        **kwargs: Additional configuration passed to GLMOCR:
            - operation: "text", "formula", "table", or "custom" (default: "text")
            - custom_prompt: Custom prompt string when operation="custom"
            - batch_size: Batch size for inference (default: 8)
            - max_new_tokens: Maximum tokens to generate (default: 8192)
    
    Returns:
        GLMOCR: Initialized model ready for inference
    """
    if model_path is None:
        model_path = "zai-org/GLM-OCR"
    
    return GLMOCR(model_path=model_path, **kwargs)


def resolve_input(model_name, ctx):
    """Define custom UI parameters for FiftyOne operators.
    
    Args:
        model_name: The model name
        ctx: ExecutionContext for operators
    
    Returns:
        None (no custom UI parameters)
    """
    pass
