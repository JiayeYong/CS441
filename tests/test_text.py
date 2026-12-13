from deltacoach.data.text import clean_comment, clean_post, n_words


def test_clean_comment_drops_delta_sentences_and_keeps_rest():
    text = "Cars pollute a lot. Thanks for the Δ! Trains are cleaner."
    assert clean_comment(text) == "Cars pollute a lot. Trains are cleaner."


def test_clean_comment_drops_edit_thanks_lines():
    text = "Point one.\n\nEdit: thanks for the delta everyone\n\nPoint two."
    out = clean_comment(text)
    assert "Edit" not in out and "Point one." in out and "Point two." in out


def test_clean_comment_keeps_unrelated_edit_lines():
    text = "Point one.\nEDIT: fixed a typo in the second paragraph"
    assert "fixed a typo" in clean_comment(text)


def test_clean_comment_handles_both_delta_codepoints():
    assert clean_comment("Good point ∆") == ""
    assert clean_comment("Good point Δ") == ""
    assert clean_comment("!delta") == ""


def test_clean_post_removes_edits_and_mod_footer():
    text = (
        "My view is X.\n\nEDIT: changed my mind thanks to u/foo\n\n"
        "_____\n\n> *Hello, users of CMV! This is a footnote from your moderators."
    )
    assert clean_post(text) == "My view is X."


def test_clean_handles_none():
    assert clean_comment(None) == "" and clean_post(None) == ""


def test_n_words():
    assert n_words("a b  c") == 3 and n_words("") == 0
