"""Post-processing module for OCR results."""

from .base_decoder import BaseRecLabelDecode
from .ctc_decoder import CTCLabelDecode

__all__ = ['BaseRecLabelDecode', 'CTCLabelDecode']
