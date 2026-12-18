from src.util.pdf_cleaning import (
    clean_pdf,
    normalize_characters,
    normalize_pdf_whitespace,
    remove_page_artifacts,
    repair_hyphenated_line_breaks,
)


def test_normalize_characters_ligatures_and_whitespace() -> None:
    raw_text = "e\ufb00ect\x00\u00a0of\r\nline"
    assert normalize_characters(raw_text) == "effect of\nline"


def test_repair_hyphenated_line_breaks() -> None:
    raw_text = "retrieval-\naugmented generation"
    assert repair_hyphenated_line_breaks(raw_text) == "retrievalaugmented generation"


def test_pdf_cleaning_artifacts_whitespace_and_pipeline() -> None:
    """pdf_cleaning strips page artifacts, normalizes whitespace, and cleans raw PDF text."""
    artifact_text = "Body line\nV\nVI\n()\n[ ]\n- -\n- iv -\nPage 1 of 5\n12\nOceanofPDF.com\nSection . . . . . 1"
    cleaned_artifacts = remove_page_artifacts(artifact_text)
    assert "Page 1 of 5" not in cleaned_artifacts
    assert "OceanofPDF.com" not in cleaned_artifacts
    assert "\nV\n" in cleaned_artifacts
    assert "\nVI\n" not in cleaned_artifacts
    assert "\n()\n" in cleaned_artifacts
    assert "\n[ ]\n" in cleaned_artifacts
    assert "\n- -\n" in cleaned_artifacts
    assert "- iv -" not in cleaned_artifacts
    assert "Body line" in cleaned_artifacts

    spaced = "Hello , world .\nNext line\n\nSecond   paragraph !"
    assert normalize_pdf_whitespace(spaced) == "Hello, world. Next line\n\nSecond paragraph!"

    raw_pdf = "First \ufb01le exam-\nple .\nPage 2 of 4\nNext  line"
    assert clean_pdf(raw_pdf) == "First file example.\n\nNext line"
    assert clean_pdf("") == ""
