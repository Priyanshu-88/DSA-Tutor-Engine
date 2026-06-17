"""
language_detector.py
Detects the language of user input text.
"""

from typing import Tuple


SUPPORTED_LANGUAGES = {
    "en": "English",
    "hi": "Hindi",
    "ta": "Tamil",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "zh-cn": "Chinese (Simplified)",
    "ar": "Arabic",
}


def detect_language(text: str) -> Tuple[str, float]:
    """
    Detect language of input text.
    
    Args:
        text: Input text
    
    Returns:
        Tuple of (language_code, confidence)
    """
    try:
        from langdetect import detect_langs
        results = detect_langs(text)
        if results:
            top = results[0]
            lang_code = top.lang
            confidence = top.prob
            return lang_code, confidence
        return "en", 1.0
    except ImportError:
        print("[LanguageDetector] langdetect not installed. Defaulting to English.")
        return "en", 1.0
    except Exception as e:
        print(f"[LanguageDetector] Detection failed: {e}. Defaulting to English.")
        return "en", 1.0


def is_supported(lang_code: str) -> bool:
    """Check if language is supported."""
    return lang_code in SUPPORTED_LANGUAGES


def get_language_name(lang_code: str) -> str:
    """Get full language name from code."""
    return SUPPORTED_LANGUAGES.get(lang_code, "Unknown")


def detect_and_validate(text: str) -> dict:
    """
    Detect language and return a full report.
    
    Returns:
        Dict with lang_code, lang_name, confidence, is_supported
    """
    lang_code, confidence = detect_language(text)
    
    # Normalize zh variants
    if lang_code.startswith("zh"):
        lang_code = "zh-cn"
    
    return {
        "lang_code": lang_code,
        "lang_name": get_language_name(lang_code),
        "confidence": round(confidence, 3),
        "is_supported": is_supported(lang_code),
        "fallback": "en" if not is_supported(lang_code) else lang_code
    }