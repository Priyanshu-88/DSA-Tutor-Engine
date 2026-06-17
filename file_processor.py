"""
file_processor.py
Handles PDF and DOCX file uploads and text extraction.
"""

import os
from pathlib import Path
from typing import Optional, Tuple


def extract_text_from_pdf(file_path: str) -> str:
    """
    Extract text from a PDF file using pdfplumber.
    
    Args:
        file_path: Path to the PDF file
    
    Returns:
        Extracted text string
    """
    try:
        import pdfplumber
        text_parts = []
        
        with pdfplumber.open(file_path) as pdf:
            print(f"[FileProcessor] PDF has {len(pdf.pages)} pages.")
            for i, page in enumerate(pdf.pages):
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(f"--- Page {i+1} ---\n{page_text}")
                
                # Also extract tables if present
                tables = page.extract_tables()
                for table in tables:
                    if table:
                        table_text = "\n".join(["\t".join([str(c) if c else "" for c in row]) for row in table])
                        text_parts.append(f"[TABLE]\n{table_text}\n[/TABLE]")
        
        extracted = "\n\n".join(text_parts)
        print(f"[FileProcessor] Extracted {len(extracted)} characters from PDF.")
        return extracted.strip()
    
    except ImportError:
        raise ImportError("pdfplumber not installed. Run: pip install pdfplumber")
    except Exception as e:
        raise RuntimeError(f"Failed to extract PDF: {str(e)}")


def extract_text_from_docx(file_path: str) -> str:
    """
    Extract text from a DOCX file using python-docx.
    
    Args:
        file_path: Path to the DOCX file
    
    Returns:
        Extracted text string
    """
    try:
        from docx import Document
        doc = Document(file_path)
        text_parts = []
        
        # Extract paragraphs
        for para in doc.paragraphs:
            if para.text.strip():
                text_parts.append(para.text.strip())
        
        # Extract tables
        for table in doc.tables:
            for row in table.rows:
                row_text = "\t".join([cell.text.strip() for cell in row.cells])
                if row_text.strip():
                    text_parts.append(row_text)
        
        extracted = "\n".join(text_parts)
        print(f"[FileProcessor] Extracted {len(extracted)} characters from DOCX.")
        return extracted.strip()
    
    except ImportError:
        raise ImportError("python-docx not installed. Run: pip install python-docx")
    except Exception as e:
        raise RuntimeError(f"Failed to extract DOCX: {str(e)}")


def extract_text_from_txt(file_path: str) -> str:
    """Extract text from plain text file."""
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read().strip()


def process_uploaded_file(file_path: str) -> Tuple[str, str]:
    """
    Auto-detect file type and extract text.
    
    Args:
        file_path: Path to uploaded file
    
    Returns:
        Tuple of (extracted_text, file_type)
    """
    path = Path(file_path)
    extension = path.suffix.lower()
    
    print(f"[FileProcessor] Processing file: {path.name} (type: {extension})")
    
    if extension == ".pdf":
        return extract_text_from_pdf(file_path), "pdf"
    elif extension in [".docx", ".doc"]:
        return extract_text_from_docx(file_path), "docx"
    elif extension in [".txt", ".md"]:
        return extract_text_from_txt(file_path), "txt"
    else:
        raise ValueError(f"Unsupported file type: {extension}. Supported: .pdf, .docx, .txt, .md")


def save_upload(file_bytes: bytes, filename: str, base_dir: str = "1_data/uploads") -> str:
    """
    Save uploaded file bytes to disk.
    
    Args:
        file_bytes: Raw file bytes
        filename: Original filename
        base_dir: Base directory for uploads
    
    Returns:
        Path where file was saved
    """
    extension = Path(filename).suffix.lower()
    
    if extension == ".pdf":
        save_dir = os.path.join(base_dir, "pdfs")
    elif extension in [".docx", ".doc"]:
        save_dir = os.path.join(base_dir, "docs")
    else:
        save_dir = base_dir
    
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, filename)
    
    with open(save_path, "wb") as f:
        f.write(file_bytes)
    
    print(f"[FileProcessor] Saved upload to: {save_path}")
    return save_path


def clean_extracted_text(text: str) -> str:
    """Clean and normalize extracted text."""
    import re
    
    # Remove excessive whitespace
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' {2,}', ' ', text)
    
    # Remove page artifacts
    text = re.sub(r'--- Page \d+ ---', '', text)
    
    return text.strip()