from src.util.pdf_cleaning import normalize_characters, repair_hyphenated_line_breaks


def test_normalize_characters_ligatures_and_whitespace() -> None:
    raw_text = "e\ufb00ect\x00\u00a0of\r\nline"
    assert normalize_characters(raw_text) == "effect of\nline"


def test_repair_hyphenated_line_breaks() -> None:
    raw_text = "retrieval-\naugmented generation"
    assert repair_hyphenated_line_breaks(raw_text) == "retrievalaugmented generation"
