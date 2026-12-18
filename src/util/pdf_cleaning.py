"""
pdf_cleaning.py: Utilities for cleaning and normalizing raw text extracted from PDF documents.
"""

import re
import sys

from src.exception import DocumentParsingError, MyException, ValidationError
from src.logger import logging

LIGATURES: dict[str, str] = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "st",
    "\ufb06": "st",
}


def normalize_characters(text: str) -> str:
    """Normalize control characters, null bytes, special whitespace, ligatures, and line endings."""
    try:
        if text is None:
            raise ValidationError("text cannot be None", sys)

        text = text.replace("\x00", "")
        text = re.sub(r"[\x01-\x08\x0e-\x1f\x7f]", "", text)
        text = re.sub(r"[\x0b\x0c\u2028\u2029]", "\n", text)

        text = re.sub(r"[\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]", " ", text)
        text = re.sub(r"[\u200b-\u200d\ufeff]", "", text)

        for original, replacement in LIGATURES.items():
            text = text.replace(original, replacement)

        return text.replace("\r\n", "\n").replace("\r", "\n")

    except MyException:
        raise
    except Exception as e:
        logging.error(f"Failed to normalize PDF characters (error_type={type(e).__name__}).")
        raise DocumentParsingError(e, sys) from e


def repair_hyphenated_line_breaks(text: str) -> str:
    """Join words split across line breaks by hyphens from PDF layout wrapping."""
    try:
        if text is None:
            raise ValidationError("text cannot be None", sys)

        return re.sub(r"(?<=\w)-[ \t]*\n[ \t]*(?=\w)", "", text)

    except MyException:
        raise
    except Exception as e:
        logging.error(f"Failed to repair hyphenated line breaks (error_type={type(e).__name__}).")
        raise DocumentParsingError(e, sys) from e


def remove_page_artifacts(text: str) -> str:
    """Remove standalone page-number artifacts, dot leaders, and known PDF watermarks.

    Args:
        text (str): PDF text containing page numbers or header/footer artifacts.

    Returns:
        str: Text with page numbers, dot leaders, and known watermarks stripped.

    Raises:
        ValidationError: If text is None.
        DocumentParsingError: If removing page artifacts fails.
    """
    try:
        if text is None:
            raise ValidationError("text cannot be None", sys)

        # Page X of Y, X of Y, Page X / Y (Arabic or Roman numerals)
        text = re.sub(
            r"(?im)^[ \t]*(?:page|pg)?\.?\s*(?:\d+|[ivxlcdm]+)\s*(?:of|/|out\s+of)\s*(?:\d+|[ivxlcdm]+)[ \t]*$",
            "",
            text,
        )

        # Prefixed page numbers: Page 1, Pg. iv, P. 12
        text = re.sub(
            r"(?im)^[ \t]*(?:page|pg|p)\.?\s*(?:\d{1,5}|[ivxlcdm]+)[ \t]*[-–—~•|\)\]\}]?[ \t]*$",
            "",
            text,
        )

        # Section/Chapter page combinations: Chapter 1-1, Section 2, A-2, 1-1
        text = re.sub(
            r"(?im)^[ \t]*(?:(?:chapter|section)(?:[ \t]*[-–—\.\:]|[ \t]+)\d{1,4}(?:[-–—]\d{1,4})?|[a-z][-–—]\d{1,4}|\d{1,3}[-–—]\d{1,4})[ \t]*$",
            "",
            text,
        )

        # Standalone Arabic numerals with optional decorators: 12, - 12 -, (12), [12], | 12 |
        text = re.sub(
            r"(?m)^[ \t]*[-–—~•|\(\[\{]?[ \t]*\d{1,5}[ \t]*[-–—~•|\)\]\}]?[ \t]*$",
            "",
            text,
        )

        # Standalone Roman numerals with optional decorators: i, ii, - iv -, (vi), [ix]
        # Restrict to front-matter numerals (i-xxxix) and avoid stripping English words (e.g., I, mix, dim, id)
        roman_pattern: str = (
            r"(?m)^[ \t]*"
            r"(?:[-–—~•|\(\[\{][ \t]*(?=[ivxIVX])(?:x{0,3}(?:ix|iv|v?i{0,3})|X{0,3}(?:IX|IV|V?I{0,3}))[ \t]*[-–—~•|\)\]\}]"
            r"|(?:x{1,3}(?:ix|iv|v?i{0,3})|ix|iv|v?i{1,3}|X{1,3}(?:IX|IV|V?I{0,3})|IX|IV|VI{1,3}|I{2,3}))"
            r"[ \t]*$"
        )
        text = re.sub(roman_pattern, "", text)

        # Repeated dot sequences (e.g., table-of-contents dot leaders, preserving ellipses like ...)
        text = re.sub(r"(?:\.[ \t]*){4,}", " ", text)

        # Known standalone watermark
        text = re.sub(r"(?im)^[ \t]*OceanofPDF\.com[ \t]*$", "", text)

        return text

    except MyException:
        raise
    except Exception as e:
        logging.error(f"Failed to remove PDF page artifacts (error_type={type(e).__name__}).")
        raise DocumentParsingError(e, sys) from e


def normalize_pdf_whitespace(text: str) -> str:
    """Collapse redundant spaces and single line breaks while preserving paragraph breaks.

    Args:
        text (str): PDF text with inconsistent whitespace or hard line breaks.

    Returns:
        str: Normalized text with paragraph breaks preserved and punctuation spacing cleaned.

    Raises:
        ValidationError: If text is None.
        DocumentParsingError: If whitespace normalization fails.
    """
    try:
        if text is None:
            raise ValidationError("text cannot be None", sys)

        text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)
        text = re.sub(r"\n{2,}", "\n\n", text)
        text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"[ \t]+([,;:!?]|\.(?!\d))", r"\1", text)
        return text.strip()

    except MyException:
        raise
    except Exception as e:
        logging.error(f"Failed to normalize PDF whitespace (error_type={type(e).__name__}).")
        raise DocumentParsingError(e, sys) from e


def clean_pdf(text: str) -> str:
    """Clean raw PDF text by normalizing characters, repairing hyphens, stripping artifacts, and normalizing whitespace.

    Args:
        text (str): Raw text extracted from a PDF page.

    Returns:
        str: Preprocessed text ready for chunking and embedding.

    Raises:
        ValidationError: If text is None.
        DocumentParsingError: If PDF text cleaning fails.
    """
    try:
        if text is None:
            raise ValidationError("text cannot be None", sys)

        if not text:
            return ""

        text = normalize_characters(text)
        text = repair_hyphenated_line_breaks(text)
        text = remove_page_artifacts(text)
        return normalize_pdf_whitespace(text)

    except MyException:
        raise
    except Exception as e:
        logging.error(f"Failed to clean PDF text (error_type={type(e).__name__}).")
        raise DocumentParsingError(e, sys) from e


__all__: list[str] = [
    "clean_pdf",
    "normalize_characters",
    "normalize_pdf_whitespace",
    "remove_page_artifacts",
    "repair_hyphenated_line_breaks",
]
