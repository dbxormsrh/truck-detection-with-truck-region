"""Compatibility imports for existing detector users."""
if __package__:
    from .core.detector import MaskStore, TruckDetector, encode_image, subtract_background
else:
    from core.detector import MaskStore, TruckDetector, encode_image, subtract_background

__all__ = ["MaskStore", "TruckDetector", "encode_image", "subtract_background"]
