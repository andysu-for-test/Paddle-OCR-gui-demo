"""Image preprocessing for OCR recognition."""

import cv2
import numpy as np


class ImagePreprocessor:
    """Image preprocessor for OCR models"""
    
    def __init__(self, target_height=48, target_width=320, 
                 mean=None, std=None, scale=None):
        """
        Initialize image preprocessor.
        
        Args:
            target_height: Target image height
            target_width: Target image width
            mean: Normalization mean values (RGB)
            std: Normalization std values (RGB)
            scale: Scale factor for input image (default 1/255.0)
        """
        self.target_height = target_height
        self.target_width = target_width
        self.mean = mean if mean is not None else np.array([0.5, 0.5, 0.5])
        self.std = std if std is not None else np.array([0.5, 0.5, 0.5])
        self.scale = scale if scale is not None else 1.0 / 255.0
        
    def set_params(self, mean, std, scale):
        """Update normalization parameters."""
        if mean is not None:
            self.mean = np.array(mean)
        if std is not None:
            self.std = np.array(std)
        if scale is not None:
            self.scale = scale
    
    def preprocess(self, img_crop):
        """
        Preprocess the cropped image for OCR.
        
        Args:
            img_crop: Input image (BGR format)
            
        Returns:
            Preprocessed image batch (NCHW format)
        """
        # Convert to grayscale if needed, then back to 3 channels
        if len(img_crop.shape) == 2:
            img_crop = cv2.cvtColor(img_crop, cv2.COLOR_GRAY2BGR)
        
        # Resize
        img_resized = self.resize(img_crop)
        
        # Normalize
        img_normalized = self.normalize(img_resized)
        
        # Transpose to CHW format
        img_transposed = img_normalized.transpose(2, 0, 1)
        
        # Add batch dimension
        img_batch = np.expand_dims(img_transposed, axis=0).astype(np.float32)
        
        return img_batch
    
    def resize(self, image):
        """
        Resize image to target height while maintaining aspect ratio.
        
        Args:
            image: Input image
            
        Returns:
            Resized image
        """
        h, w = image.shape[:2]
        
        # Calculate new width to maintain aspect ratio with target height
        ratio = self.target_height / float(h)
        new_w = int(w * ratio)
        
        # Resize
        resized = cv2.resize(image, (new_w, self.target_height))
        
        # Optional: Pad to nearest 32 pixels (common for OCR models)
        # This helps with model performance and some models require specific alignment
        padding = 0
        if new_w % 32 != 0:
            padding = 32 - (new_w % 32)
            resized = cv2.copyMakeBorder(resized, 0, 0, 0, padding, 
                                       cv2.BORDER_CONSTANT, value=[0, 0, 0])
            
        return resized
    
    def normalize(self, image):
        """
        Normalize image with mean and std.
        
        Args:
            image: Input image (0-255 range)
            
        Returns:
            Normalized image
        """

from enum import Enum
import math

class ResizeMethod(Enum):
    DEFAULT = "default"  # Current implementation (Resize & Norm)
    PADDLE_NATIVE = "paddle_native"  # Paddle native implementation (Padding & Norm)


class ImagePreprocessor:
    """Image preprocessor for OCR models"""
    
    def __init__(self, target_height=48, target_width=320, 
                 mean=None, std=None, scale=None):
        """
        Initialize image preprocessor.
        
        Args:
            target_height: Target image height
            target_width: Target image width
            mean: Normalization mean values (RGB)
            std: Normalization std values (RGB)
            scale: Scale factor for input image (default 1/255.0)
        """
        self.target_height = target_height
        self.target_width = target_width
        self.mean = mean if mean is not None else np.array([0.5, 0.5, 0.5])
        self.std = std if std is not None else np.array([0.5, 0.5, 0.5])
        self.scale = scale if scale is not None else 1.0 / 255.0
        
    def set_params(self, mean, std, scale):
        """Update normalization parameters."""
        if mean is not None:
            self.mean = np.array(mean)
        if std is not None:
            self.std = np.array(std)
        if scale is not None:
            self.scale = scale
    
    def preprocess(self, img_crop, method=ResizeMethod.DEFAULT):
        """
        Preprocess the cropped image for OCR.
        
        Args:
            img_crop: Input image (BGR format)
            method: Preprocessing method (default: ResizeMethod.DEFAULT)
            
        Returns:
            Preprocessed image batch (NCHW format)
        """
        # Convert to grayscale if needed, then back to 3 channels
        if len(img_crop.shape) == 2:
            img_crop = cv2.cvtColor(img_crop, cv2.COLOR_GRAY2BGR)
        
        if method == ResizeMethod.PADDLE_NATIVE:
            return self.preprocess_paddle(img_crop)
            
        # Default implementation
        
        # Resize
        img_resized = self.resize(img_crop)
        
        # Normalize
        img_normalized = self.normalize(img_resized)
        
        # Transpose to CHW format
        img_transposed = img_normalized.transpose(2, 0, 1)
        
        # Add batch dimension
        img_batch = np.expand_dims(img_transposed, axis=0).astype(np.float32)
        
        return img_batch
    
    def preprocess_paddle(self, img):
        """
        Native PaddleOCR preprocessing (Padding + Specific Norm).
        Logic adapted from PaddleOCR/ppocr/data/imaug/rec_img_aug.py -> resize_norm_img
        """
        imgC = 3
        imgH = self.target_height
        imgW = self.target_width
        
        h, w = img.shape[:2]
        ratio = w / float(h)
        
        if math.ceil(imgH * ratio) > imgW:
            resized_w = imgW
        else:
            resized_w = int(math.ceil(imgH * ratio))
            
        resized_image = cv2.resize(img, (resized_w, imgH))
        
        # Normalize: (x - 0.5) / 0.5 for range [-1, 1] usually, but implementation uses passed params
        # PaddleOCR default is often (x/255 - 0.5) / 0.5
        resized_image = resized_image.astype("float32")
        
        # PaddleOCR rec_img_aug.py logic:
        # resized_image = resized_image.transpose((2, 0, 1)) / 255
        # resized_image -= 0.5
        # resized_image /= 0.5
        
        # Note: We should verify if we should use self.mean/std or fixed 0.5
        # For "Native Paddle", it typically implies the standard hardcoded values 
        # unless overridden. Let's strictly follow the reference implementation logic 
        # but keep it adaptable if needed.
        # Reference: resized_image -= 0.5; resized_image /= 0.5
        
        resized_image = resized_image.transpose((2, 0, 1)) / 255.0
        resized_image -= 0.5
        resized_image /= 0.5
        
        padding_im = np.zeros((imgC, imgH, imgW), dtype=np.float32)
        padding_im[:, :, 0:resized_w] = resized_image
        
        # Add batch dimension
        img_batch = np.expand_dims(padding_im, axis=0)
        
        return img_batch
    
    def resize(self, image):
        """
        Resize image to target height while maintaining aspect ratio.
        
        Args:
            image: Input image
            
        Returns:
            Resized image
        """
        h, w = image.shape[:2]
        
        # Calculate new width to maintain aspect ratio with target height
        ratio = self.target_height / float(h)
        new_w = int(w * ratio)
        
        # Resize
        resized = cv2.resize(image, (new_w, self.target_height))
        
        # Optional: Pad to nearest 32 pixels (common for OCR models)
        # This helps with model performance and some models require specific alignment
        padding = 0
        if new_w % 32 != 0:
            padding = 32 - (new_w % 32)
            resized = cv2.copyMakeBorder(resized, 0, 0, 0, padding, 
                                       cv2.BORDER_CONSTANT, value=[0, 0, 0])
            
        return resized
    
    def normalize(self, image):
        """
        Normalize image with mean and std.
        
        Args:
            image: Input image (0-255 range)
            
        Returns:
            Normalized image
        """
        # Scale to range (e.g., 0-1 or 0-255)
        img_normalized = image.astype(np.float32) * self.scale
        
        # Subtract mean and divide by std
        mean = self.mean.reshape(1, 1, 3)
        std = self.std.reshape(1, 1, 3)
        img_normalized = (img_normalized - mean) / std
        
        return img_normalized
