"""EmerGen — lightweight CPU-friendly tumour/abnormality classifier with explanations."""

from emergen.config import CLASSES, EmerGenConfig, load_labels
from emergen.model import build_model, count_parameters
from emergen.infer import EmerGenPredictor

__all__ = ["CLASSES", "EmerGenConfig", "load_labels", "build_model", "count_parameters", "EmerGenPredictor"]
__version__ = "0.1.0"
