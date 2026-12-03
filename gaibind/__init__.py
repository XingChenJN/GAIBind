# GAIBind package initialization

# Import the main GAIBind model
from .model.transformer.graphormer import GAIBind

# Backward compatibility alias
Interformer = GAIBind

__version__ = "1.0.0"
__author__ = "GAIBind Development Team"