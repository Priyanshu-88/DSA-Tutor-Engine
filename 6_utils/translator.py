"""
translator.py
Optional translation layer for multilingual support.
"""

from typing import Optional


def translate_text(text: str, target_lang: str, source_lang: str = "auto") -> str:
    """
    Translate text using deep-translator (Google Translate backend).
    
    Args:
        text: Text to translate
        target_lang: Target language code (e.g., 'hi', 'ta', 'fr')
        source_lang: Source language code or 'auto'
    
    Returns:
        Translated text
    """
    try:
        from deep_translator import GoogleTranslator
        
        # Map short codes
        lang_map = {
            "hi": "hi",
            "ta": "ta",
            "fr": "fr",
            "de": "de",
            "es": "es",
            "zh-cn": "zh-CN",
            "ar": "ar",
            "en": "en"
        }
        
        target = lang_map.get(target_lang, target_lang)
        
        if target == "en":
            return text  # No translation needed
        
        # Split into chunks to avoid length limits (5000 char limit)
        chunks = _split_text(text, max_chars=4500)
        translated_chunks = []
        
        for chunk in chunks:
            translated = GoogleTranslator(
                source=source_lang,
                target=target
            ).translate(chunk)
            translated_chunks.append(translated)
        
        return "\n".join(translated_chunks)
    
    except ImportError:
        print("[Translator] deep-translator not installed. Returning original text.")
        return text
    except Exception as e:
        print(f"[Translator] Translation failed: {e}. Returning original text.")
        return text


def _split_text(text: str, max_chars: int = 4500) -> list:
    """Split text into chunks respecting paragraph boundaries."""
    if len(text) <= max_chars:
        return [text]
    
    chunks = []
    paragraphs = text.split("\n\n")
    current_chunk = ""
    
    for para in paragraphs:
        if len(current_chunk) + len(para) + 2 <= max_chars:
            current_chunk += para + "\n\n"
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = para + "\n\n"
    
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    return chunks


def translate_summary_only(full_response: str, target_lang: str) -> str:
    """
    Extract and translate only key insights section for efficiency.
    
    Args:
        full_response: Full LLM response
        target_lang: Target language code
    
    Returns:
        Translated summary
    """
    import re
    
    match = re.search(r"## 💡 KEY INSIGHTS(.*?)(?=## |$)", full_response, re.DOTALL)
    if match:
        insights = match.group(1).strip()
        translated = translate_text(insights, target_lang)
        return f"## 💡 KEY INSIGHTS ({target_lang.upper()})\n{translated}"
    
    return ""