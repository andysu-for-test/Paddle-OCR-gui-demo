"""Model configuration data class."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelConfig:
    """Configuration for OCR model"""
    name: str
    path: str
    dict_path: Optional[str] = None
    ir_version: Optional[str] = None
    opset_version: Optional[str] = None
    input_name: Optional[str] = None
    input_shape: Optional[tuple] = None
    # Parameters from model settings (aligning with C++)
    mean: Optional[list] = None  # e.g., [127.5, 127.5, 127.5] or [0.5, 0.5, 0.5]
    std: Optional[list] = None   # e.g., [127.5, 127.5, 127.5] or [0.5, 0.5, 0.5]
    scale: float = 1.0/255.0     # Scale factor to normalize input (1.0 or 1/255)
    
    def __str__(self):
        return (f"ModelConfig(name={self.name}, "
                f"IR={self.ir_version}, "
                f"Opset={self.opset_version}, "
                f"Mean={self.mean}, Std={self.std})")
