"""Model manager for loading and managing ONNX models."""

import os
import onnx
import onnxruntime as ort
from .model_config import ModelConfig


class ModelManager:
    """Manager for ONNX OCR models"""
    
    def __init__(self):
        self.session = None
        self.config = None
    
    def load_model(self, model_path):
        """
        Load ONNX model.
        
        Args:
            model_path: Path to ONNX model file
            
        Returns:
            ort.InferenceSession: Loaded model session
        """
        self.session = ort.InferenceSession(model_path)
        self.config = self.get_model_info(model_path)
        return self.session
    
    def get_model_info(self, model_path):
        """
        Get model metadata.
        
        Args:
            model_path: Path to ONNX model file
            
        Returns:
            ModelConfig: Model configuration
        """
        try:
            onnx_model = onnx.load(model_path)
            ir_version = str(onnx_model.ir_version)
            opset_version = str(onnx_model.opset_import[0].version) if onnx_model.opset_import else "Unknown"
        except Exception as e:
            print(f"⚠ 無法讀取 ONNX 模型元資料: {e}")
            ir_version = "Unknown"
            opset_version = "Unknown"
        
        # Get input info if session is loaded
        input_name = None
        input_shape = None
        if self.session:
            input_info = self.session.get_inputs()[0]
            input_name = input_info.name
            input_shape = input_info.shape
        
        model_name = os.path.basename(model_path)
        dict_path = self.get_dict_path(model_path)
        
        return ModelConfig(
            name=model_name,
            path=model_path,
            dict_path=dict_path,
            ir_version=ir_version,
            opset_version=opset_version,
            input_name=input_name,
            input_shape=input_shape,
            # Set default parameters matching C++ implementation
            # parameters: {"mean": [127.5, 127.5, 127.5], "std": [127.5, 127.5, 127.5], "color_space": 1}
            mean=[127.5, 127.5, 127.5],
            std=[127.5, 127.5, 127.5],
            scale=1.0
        )
    
    def get_dict_path(self, model_path):
        """
        Get dictionary path for the model.
        
        Args:
            model_path: Path to ONNX model file
            
        Returns:
            str: Path to dictionary file, or None if not found
        """
        model_dir = os.path.dirname(model_path)
        model_name = os.path.basename(model_path)
        name_without_ext = os.path.splitext(model_name)[0]
        
        # Helper to check paths in a directory
        def check_dir_for_dict(search_dir):
            if not os.path.isdir(search_dir):
                return None
                
            # Priority 1: Version-specific checks
            if "v5" in model_path.lower() or "ppocrv5" in model_name.lower():
                target_dict = os.path.join(search_dir, "ppocrv5_en_dict_new.txt")
                if os.path.exists(target_dict):
                    return target_dict
            
            if "v4" in model_path.lower() or "ppocrv4" in model_name.lower():
                 target_dict = os.path.join(search_dir, "PP-OCRv4_dict.txt")
                 if os.path.exists(target_dict):
                    return target_dict

            if "v3" in model_path.lower() or "ppocrv3" in model_name.lower():
                 target_dict = os.path.join(search_dir, "PP-OCRv3_dict.txt")
                 if os.path.exists(target_dict):
                    return target_dict

            if "finetune" in model_path.lower():
                 target_dict = os.path.join(search_dir, "PP-OCRv4_dict.txt")
                 if os.path.exists(target_dict):
                    return target_dict
            
            # Priority 2: Check for {model_name}_dict.txt
            target_dict = os.path.join(search_dir, f"{name_without_ext}_dict.txt")
            if os.path.exists(target_dict):
                return target_dict
                
            return None
        
        # 1. Search in valid model directory
        dict_path = check_dir_for_dict(model_dir)
        if dict_path:
            return dict_path
            
        # 2. Search in parent directory (e.g. model in model/v5/rec/, dict in model/v5/)
        parent_dir = os.path.dirname(model_dir)
        dict_path = check_dir_for_dict(parent_dir)
        if dict_path:
            return dict_path
            
        # 3. Fallback: Search for any *_dict.txt in the same directory if there's only one
        if os.path.isdir(model_dir):
            dict_files = [f for f in os.listdir(model_dir) if f.endswith('_dict.txt')]
            if len(dict_files) == 1:
                return os.path.join(model_dir, dict_files[0])
                
        return None
    
    def predict(self, input_data):
        """
        Run inference on input data.
        
        Args:
            input_data: Preprocessed input data
            
        Returns:
            Model output
        """
        if self.session is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        input_name = self.session.get_inputs()[0].name
        output = self.session.run(None, {input_name: input_data})[0]
        return output
