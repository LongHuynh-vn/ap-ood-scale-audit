"""Text variants for the quote and builder-space tests, with the checks that go with them.

Usage:
    python src/variants.py                   write the variant manifests and the check report
    python src/variants.py --examples        also print before/after snippets of my example documents
    python src/variants.py --show-decisions  also print the classifier's doubtful cases (not saved)

Three transforms, all applied to the fixed evaluation documents in cache/manifest/:

repair(article, positions)
    Removes the space that the Hugging Face builder of cnn_dailymail put in front of the
    full stop it appends to lines without end punctuation ("... on Tuesday night ." becomes
    "... on Tuesday night."). The character positions come from
    src/test_period_offsets.json.gz, one list per test article id. I derived that file
    earlier by rebuilding all 11,490 test articles from the original story archives
    (cnn_stories.tgz and dailymail_stories.tgz, at revision 11343c37 of
    abisee/cnn_dailymail) with the builder's own line rule, once with " ." and once with
    ".", and keeping the positions only after the " ." version matched the released
    article byte for byte. 1,082 spaces in 435 of 1,093 CNN articles, 73,140 spaces in
    10,313 of 10,397 Daily Mail articles. The uncompressed JSON has SHA-256
    702b756b16b3eb97ed128552d071989788973c3d4233306d0938d7577b02e539, which load_offsets
    checks. The repair touches nothing else, so other " ." sequences in the text stay.

single_to_double(text)
    Daily Mail sets speech in single quotes ('It's a disgrace,' said Hiddink). This turns
    the quotation marks, and only those, into the ASCII double quote that BBC and CNN use.
    Apostrophes in contractions (it's), possessives (side's, players' union) and elisions
    ('66, rock 'n' roll) stay as they are, whether straight or curly.

double_to_single(text)
    The reverse house style for BBC text: every double quotation mark becomes an ASCII
    single quote. No apostrophe is touched because no single quote character is touched.

Both quote transforms replace one character by one character, so the text keeps its
length and every check below can compare position by position.

Variant manifests written to cache/manifest/variants/ (same line format as the base
manifests plus a "changed" flag):
    cnn_test_rep, dm_test_rep           builder spaces removed
    cnn_test_rep_s2d, dm_test_rep_s2d   builder spaces removed, then ' to "
    xsum_test_d2s                       " to '
    cal_d2s                             " to ' on the calibration documents (not used
                                        for the threshold, which stays on unmodified text)
Placebo edits of the same marks in XSum test, to tell the single-quote house style apart
from any edit of the punctuation:
    xsum_test_dcurly                    " to the curly double pair
    xsum_test_scurly                    " to the curly single pair
    xsum_test_nomarks                   " deleted
    xsum_test_semi                      the marks stay, one comma of the same paragraph per
                                        mark becomes ; (about half as many edits as marks)
    xsum_test_semi_doc                  the same with the nearest comma anywhere in the
                                        document (as many edits as marks)
And one more for Daily Mail:
    dm_test_rep_s2d_fold                after ' to ", the curly single characters that are
                                        left (apostrophes inside words) become straight
The check report goes to results/quotes/variant_checks.json. It holds counts only, and
snippets only for the few documents named in EXAMPLE_IDS.
"""
import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "cache" / "manifest"
VARIANTS = MANIFEST / "variants"
OFFSETS = ROOT / "src" / "test_period_offsets.json.gz"
OFFSETS_SHA256 = "702b756b16b3eb97ed128552d071989788973c3d4233306d0938d7577b02e539"
REPORT = ROOT / "results" / "quotes" / "variant_checks.json"

SINGLE = "'‘’"          # ' and the curly pair
DOUBLE = '"“”'          # " and the curly pair
OPEN_CURLY, CLOSE_CURLY = "‘", "’"

# What may follow an opening quote besides a letter or digit.
OPEN_NEXT = "£$€([#@…-"
# A closing quote after one of these is a certain closing quote, never a possessive.
CLOSE_PREV = ".,!?;:…)-"
# Words that start with an apostrophe. Two digits cover '66 and '90s.
ELISION = re.compile(r"(?:\d\d(?:s)?|em|til|cause|cos|coz|tis|twas|bout)(?![A-Za-z0-9])", re.I)
N_ELISION = re.compile(r"(?<![A-Za-z0-9])['’]n['’](?![A-Za-z0-9])")
SENTENCE_END = re.compile(r"[.!?]['\"’”]?\s")
# A quoted phrase that closes right after a letter is short. 99% of the ones that end
# in s on BBC text have at most 12 words.
LONGEST_PHRASE = 12


# ----------------------------------------------------------------------------
# builder spaces
# ----------------------------------------------------------------------------

def load_offsets(path=OFFSETS):
    """Return {article id: [character positions of the inserted spaces]}."""
    raw = gzip.decompress(Path(path).read_bytes())
    if hashlib.sha256(raw).hexdigest() != OFFSETS_SHA256:
        raise ValueError("the offsets file is not the one I derived")
    return json.loads(raw)


def repair(article, positions):
    """Drop the builder's space before each appended full stop.

    The positions index Unicode characters of the released article. I refuse to guess:
    if a position does not sit on " ." the article is not the released one.
    """
    pieces, start = [], 0
    for pos in positions:
        if pos < start or article[pos:pos + 2] != " .":
            raise ValueError("the article does not match its offsets")
        pieces.append(article[start:pos])
        start = pos + 1
    pieces.append(article[start:])
    return "".join(pieces)


def article_key(manifest_id):
    """The manifests prefix cnn_dailymail ids with 'cnndm-<split>-'. The offsets do not."""
    return manifest_id.rsplit("-", 1)[-1]


# ----------------------------------------------------------------------------
# quotes
# ----------------------------------------------------------------------------

def classify_single_quotes(text):
    """Label every single quote character in the text.

    Returns a list of (position, label) with label one of
        "open"        opening quotation mark
        "close"       closing quotation mark
        "internal"    apostrophe between two letters or digits (it's, O'Neill, side's)
        "elision"     apostrophe at the start of a word ('66, 'em, rock 'n' roll)
        "possessive"  apostrophe after a plural s (players' union), no quotation open
        "possessive_in_quote"  the same inside an open quotation, where it is a decision
        "stray"       after a letter, before a space, and no quotation is open
    Only "open" and "close" are quotation marks.

    The scan keeps one bit of state, whether a quotation is open. A new paragraph resets
    it, because a quotation that runs over several paragraphs opens again at the start of
    each one. Daily Mail text in the dataset has no line breaks, so there an opening mark
    while a quotation is already open is simply another opening mark.

    The one real ambiguity is an s followed by a quote and a space, which is a closing
    mark in "the 'Blues' won" and a possessive in "'my parents' house,' he said". Speech
    closes after punctuation, so a closing mark right after a letter belongs to a short
    quoted phrase inside one sentence. I therefore read s' as a possessive, and leave
    it, if any of these holds:
      the quotation opened in an earlier sentence;
      the next quote character that decides anything is a closing mark, so the
        quotation is still running;
      the quotation reads as speech and not as a quoted phrase (it opens after
        punctuation or at the start of a paragraph, or has a comma in it) and is longer
        than two words;
      the quotation is longer than LONGEST_PHRASE words.
    On BBC text reset with single quotes, where I know which marks are quotation marks,
    this keeps the possessives at the price of a few closing marks that stay single
    (the numbers are in results/quotes/variant_checks.json).
    """
    n = len(text)
    spots = [i for i, ch in enumerate(text) if ch in SINGLE]
    labels = {}
    for m in N_ELISION.finditer(text):
        labels[m.start()] = "elision"
        labels[m.end() - 1] = "elision"

    def neighbours(i):
        return (text[i - 1] if i > 0 else " "), (text[i + 1] if i + 1 < n else " ")

    def could_open(i):
        prev, nxt = neighbours(i)
        if text[i] == CLOSE_CURLY or prev.isalnum():
            return False
        return nxt.isalnum() or nxt in OPEN_NEXT

    def certain_close(i):
        prev, nxt = neighbours(i)
        return text[i] != OPEN_CURLY and prev in CLOSE_PREV and not nxt.isalnum()

    def s_then_space(i):
        prev, nxt = neighbours(i)
        return text[i] != OPEN_CURLY and prev in "sS" and nxt.isspace()

    is_open = False
    opened_at = -1
    last_break = -1
    for k, i in enumerate(spots):
        # a line break since the last quote character starts a new paragraph
        brk = text.rfind("\n", 0, i)
        if brk > last_break:
            last_break = brk
            if brk > opened_at:
                is_open = False
        if i in labels:
            continue
        ch = text[i]
        prev, nxt = neighbours(i)
        if prev.isalnum() and nxt.isalnum():
            labels[i] = "internal"
            continue
        if ch == OPEN_CURLY or could_open(i):
            if ELISION.match(text, i + 1):
                labels[i] = "elision"
                continue
            if is_open and prev in ".,!?;" and ch != OPEN_CURLY:
                # "said.'It" with the space missing: the mark closes what is open
                labels[i] = "close"
                is_open = False
                continue
            labels[i] = "open"
            is_open, opened_at = True, i
            continue
        # from here on the character can only close a quotation or be an apostrophe
        if certain_close(i):
            # right after sentence punctuation it is a closing mark even if I missed
            # where the quotation opened
            labels[i] = "close"
            is_open = False
            continue
        if not is_open:
            labels[i] = "possessive" if s_then_space(i) else "stray"
            continue
        if s_then_space(i):
            inside = text[opened_at + 1:i]
            same_sentence = SENTENCE_END.search(text, opened_at, i) is None
            still_running = False
            for j in spots[k + 1:]:
                before, after = neighbours(j)
                if j in labels or (before.isalnum() and after.isalnum()) or s_then_space(j):
                    continue  # apostrophes and further s' cases decide nothing
                still_running = not (text[j] == OPEN_CURLY or could_open(j))
                break
            before_open = text[:opened_at].rstrip(" \t ")[-1:] or "\n"
            speech = before_open in ".,:;!?\n'\"‘’“”" or ", " in inside
            n_words = len(inside.split())
            if (not same_sentence or still_running or (speech and n_words > 2)
                    or n_words > LONGEST_PHRASE):
                labels[i] = "possessive_in_quote"
                continue
        labels[i] = "close"
        is_open = False
    return [(i, labels[i]) for i in spots]


def single_to_double(text, with_labels=False):
    """Reset single quotation marks as ASCII double quotes. Apostrophes stay."""
    labels = classify_single_quotes(text)
    out = list(text)
    for i, label in labels:
        if label in ("open", "close"):
            out[i] = '"'
    new = "".join(out)
    return (new, labels) if with_labels else new


def double_to_single(text):
    """Reset every double quotation mark, straight or curly, as an ASCII single quote."""
    return "".join("'" if ch in DOUBLE else ch for ch in text)


# ----------------------------------------------------------------------------
# placebo edits
# ----------------------------------------------------------------------------
# Each of these touches the same places as double_to_single, the ASCII double quotation
# marks of BBC text, but does not produce the Daily Mail convention. They tell a reaction
# to the single-quote house style apart from a reaction to any edit of the punctuation.

def _opens(text, i):
    """True if the ASCII double quote at i opens a quotation (space before, text after)."""
    prev = text[i - 1] if i > 0 else " "
    nxt = text[i + 1] if i + 1 < len(text) else " "
    return (prev.isspace() or prev in "([{-–—/'‘") and not nxt.isspace()


def double_to_curly_double(text):
    """ "..." becomes “...”: same marks, typographic form."""
    return "".join(("“" if _opens(text, i) else "”") if ch == '"' else ch for i, ch in enumerate(text))


def double_to_curly_single(text):
    """ "..." becomes ‘...’: single marks, but not the ASCII ones the Daily Mail text uses most."""
    return "".join(("‘" if _opens(text, i) else "’") if ch == '"' else ch for i, ch in enumerate(text))


def delete_double(text):
    """The ASCII double quotation marks are removed."""
    return text.replace('"', "")


def comma_to_semicolon(text, whole_document=False):
    """One comma becomes a semicolon for every ASCII double quotation mark.

    For each mark I take the nearest comma that is still free, so the edit sits in the
    same places as the swap, and the marks themselves stay. With whole_document=False
    the comma must be in the mark's own paragraph, which leaves about half of the marks
    without one. With whole_document=True it may be anywhere in the document, so the
    number of edits equals the number of marks unless the document runs out of commas.
    """
    out = list(text)
    taken = set()
    commas = [c for c, ch in enumerate(text) if ch == ","]
    for m, ch in enumerate(text):
        if ch != '"':
            continue
        lo, hi = 0, len(text)
        if not whole_document:
            lo = text.rfind("\n", 0, m) + 1
            hi = text.find("\n", m)
            hi = len(text) if hi < 0 else hi
        best = None
        for c in commas:
            if lo <= c < hi and c not in taken and (best is None or abs(c - m) < abs(best - m)):
                best = c
        if best is not None:
            taken.add(best)
            out[best] = ";"
    return "".join(out)


def comma_to_semicolon_same_count(text):
    return comma_to_semicolon(text, whole_document=True)


def fold_curly_single(text):
    """Curly single quote characters become straight ones (apostrophes inside words too)."""
    return text.replace("‘", "'").replace("’", "'")


# ----------------------------------------------------------------------------
# manifests
# ----------------------------------------------------------------------------

def read_manifest(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_manifest(path, docs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_variant(base, fn):
    docs = []
    for d in base:
        new = fn(d)
        docs.append({"id": d["id"], "text": new, "changed": new != d["text"]})
    return docs


# Every variant that gets embedded, with the split it derives from. A document that a
# variant leaves unchanged inside the truncated input keeps the score of that split.
# Parents come before their children.
PARENT = {
    "cnn_test_rep": "cnn_test",
    "dm_test_rep": "dm_test",
    "cnn_test_rep_s2d": "cnn_test_rep",
    "dm_test_rep_s2d": "dm_test_rep",
    "xsum_test_d2s": "xsum_test",
    "xsum_test_dcurly": "xsum_test",
    "xsum_test_scurly": "xsum_test",
    "xsum_test_nomarks": "xsum_test",
    "xsum_test_semi": "xsum_test",
    "xsum_test_semi_doc": "xsum_test",
    "dm_test_rep_s2d_fold": "dm_test_rep_s2d",
}
PLACEBOS = {
    "xsum_test_dcurly": double_to_curly_double,
    "xsum_test_scurly": double_to_curly_single,
    "xsum_test_nomarks": delete_double,
    "xsum_test_semi": comma_to_semicolon,
    "xsum_test_semi_doc": comma_to_semicolon_same_count,
}

# Documents I quote as examples. I picked them by reading: transport, business and sport.
EXAMPLE_IDS = (
    "40520319",   # an airline ends a summer route early
    "38323037",   # a central bank raises its key rate
    "34543002",   # a football manager signs a new contract
    "cnndm-test-865c457d4e3c3d51360ab909674756e3cc06ce84",   # a long flight delay
    "cnndm-test-244dc889d4e734430dab1d6d1804b9a30be93abf",   # a football manager on a former colleague
)


def build():
    """Write every variant manifest. Returns {name: (base docs, variant docs)}."""
    offsets = load_offsets()
    out = {}
    for split in ("cnn_test", "dm_test"):
        base = read_manifest(MANIFEST / f"{split}.jsonl")
        rep = make_variant(base, lambda d: repair(d["text"], offsets[article_key(d["id"])]))
        out[f"{split}_rep"] = (base, rep)
        out[f"{split}_rep_s2d"] = (rep, make_variant(rep, lambda d: single_to_double(d["text"])))
    for split in ("xsum_test", "cal"):
        base = read_manifest(MANIFEST / f"{split}.jsonl")
        out[f"{split}_d2s"] = (base, make_variant(base, lambda d: double_to_single(d["text"])))
    base = out["xsum_test_d2s"][0]
    for name, fn in PLACEBOS.items():
        out[name] = (base, make_variant(base, lambda d: fn(d["text"])))
    s2d = out["dm_test_rep_s2d"][1]
    out["dm_test_rep_s2d_fold"] = (s2d, make_variant(s2d, lambda d: fold_curly_single(d["text"])))
    for name, (_, docs) in out.items():
        write_manifest(VARIANTS / f"{name}.jsonl", docs)
    return out, offsets


# ----------------------------------------------------------------------------
# checks
# ----------------------------------------------------------------------------

# Independent of the classifier: an apostrophe between two letters or digits.
INTERNAL = re.compile(r"(?<=[A-Za-z0-9])['’](?=[A-Za-z0-9])")
# Independent of the classifier: plural possessive, s' followed by a lower-case word.
PLURAL = re.compile(r"(?<=[a-z]s)['’](?= [a-z])")
NON_INTERNAL_OPEN = re.compile(r"(?<![A-Za-z0-9])'")


def changed_positions(a, b):
    assert len(a) == len(b)
    return [i for i in range(len(a)) if a[i] != b[i]]


def check_s2d(base_docs, new_docs):
    """Checks for ' to " on real documents. base_docs are the texts before the transform."""
    r = {
        "n_docs": len(base_docs), "n_changed_docs": 0, "length_preserved": True,
        "only_single_quotes_became_ascii_double": True,
        "internal_apostrophes": 0, "internal_apostrophes_preserved": 0,
        "plural_possessive_candidates": 0, "plural_possessive_candidates_preserved": 0,
        "docs_without_single_quote_chars": 0, "docs_without_single_quote_chars_identical": 0,
        "docs_with_only_internal_apostrophes": 0, "docs_with_only_internal_apostrophes_identical": 0,
        "idempotent_docs": 0, "labels": {}, "marks_changed": 0,
        "docs_with_double_quotes_before": 0, "docs_with_stray": 0,
    }
    changed_plural = []
    undecided = {"stray": [], "possessive_in_quote": []}
    for b, v in zip(base_docs, new_docs):
        t, u = b["text"], v["text"]
        r["length_preserved"] &= len(t) == len(u)
        pos = changed_positions(t, u)
        r["n_changed_docs"] += bool(pos)
        r["marks_changed"] += len(pos)
        r["only_single_quotes_became_ascii_double"] &= all(t[i] in SINGLE and u[i] == '"' for i in pos)
        posset = set(pos)
        internal = [m.start() for m in INTERNAL.finditer(t)]
        r["internal_apostrophes"] += len(internal)
        r["internal_apostrophes_preserved"] += sum(i not in posset for i in internal)
        plural = [m.start() for m in PLURAL.finditer(t)]
        r["plural_possessive_candidates"] += len(plural)
        r["plural_possessive_candidates_preserved"] += sum(i not in posset for i in plural)
        for i in plural:
            if i in posset:
                changed_plural.append({"id": b["id"], "before": t[max(0, i - 60):i + 40]})
        n_single = sum(ch in SINGLE for ch in t)
        if n_single == 0:
            r["docs_without_single_quote_chars"] += 1
            r["docs_without_single_quote_chars_identical"] += t == u
        elif n_single == len(internal):
            r["docs_with_only_internal_apostrophes"] += 1
            r["docs_with_only_internal_apostrophes_identical"] += t == u
        r["idempotent_docs"] += single_to_double(u) == u
        r["docs_with_double_quotes_before"] += any(ch in DOUBLE for ch in t)
        labels = classify_single_quotes(t)
        r["docs_with_stray"] += any(label == "stray" for _, label in labels)
        for i, label in labels:
            r["labels"][label] = r["labels"].get(label, 0) + 1
            if label in undecided and len(undecided[label]) < 60:
                undecided[label].append({"id": b["id"], "around": t[max(0, i - 70):i + 40]})
    # Text for reading at the terminal (--show-decisions). It is not saved.
    r["text"] = {"plural_possessive_candidates_changed": changed_plural[:60], **undecided}
    return r


def check_d2s(base_docs, new_docs):
    """Checks for " to ' on real documents, with the round trip back through ' to "."""
    r = {
        "n_docs": len(base_docs), "n_changed_docs": 0, "length_preserved": True,
        "only_double_quotes_became_ascii_single": True,
        "single_quote_chars": 0, "single_quote_chars_preserved": 0,
        "internal_apostrophes": 0, "internal_apostrophes_preserved": 0,
        "docs_without_double_quotes": 0, "docs_without_double_quotes_identical": 0,
        "idempotent_docs": 0, "marks_changed": 0, "curly_double_marks": 0,
        "round_trip": {
            "docs_with_ascii_double_only": 0, "docs_restored_exactly": 0,
            "true_marks": 0, "true_marks_restored": 0,
            "original_single_chars": 0, "original_single_chars_left_alone": 0,
            "original_internal_apostrophes": 0, "original_internal_apostrophes_left_alone": 0,
            "original_non_internal_single_chars": 0, "original_non_internal_single_chars_left_alone": 0,
        },
    }
    missed, overdone = [], []
    rt = r["round_trip"]
    rule = rt["s_quote_space"] = {"closing_marks": 0, "closing_marks_converted": 0,
                                  "possessives_in_speech": 0, "possessives_in_speech_kept": 0}
    for b, v in zip(base_docs, new_docs):
        t, u = b["text"], v["text"]
        r["length_preserved"] &= len(t) == len(u)
        pos = changed_positions(t, u)
        posset = set(pos)
        r["n_changed_docs"] += bool(pos)
        r["marks_changed"] += len(pos)
        r["curly_double_marks"] += sum(t[i] != '"' for i in pos)
        r["only_double_quotes_became_ascii_single"] &= all(t[i] in DOUBLE and u[i] == "'" for i in pos)
        singles = [i for i, ch in enumerate(t) if ch in SINGLE]
        r["single_quote_chars"] += len(singles)
        r["single_quote_chars_preserved"] += sum(t[i] == u[i] for i in singles)
        internal = {m.start() for m in INTERNAL.finditer(t)}
        r["internal_apostrophes"] += len(internal)
        r["internal_apostrophes_preserved"] += sum(t[i] == u[i] for i in internal)
        if not any(ch in DOUBLE for ch in t):
            r["docs_without_double_quotes"] += 1
            r["docs_without_double_quotes_identical"] += t == u
        r["idempotent_docs"] += double_to_single(u) == u
        # Round trip. In u every position in pos is a quotation mark by construction, so
        # the BBC text gives me labelled data for the classifier behind single_to_double.
        if any(t[i] != '"' for i in pos):
            continue  # curly marks cannot come back as curly
        rt["docs_with_ascii_double_only"] += 1
        back = single_to_double(u)
        rt["docs_restored_exactly"] += back == t
        rt["true_marks"] += len(pos)
        rt["true_marks_restored"] += sum(back[i] == '"' for i in pos)
        rt["original_single_chars"] += len(singles)
        rt["original_single_chars_left_alone"] += sum(back[i] == t[i] for i in singles)
        rt["original_internal_apostrophes"] += len(internal)
        rt["original_internal_apostrophes_left_alone"] += sum(back[i] == t[i] for i in internal)
        rest = [i for i in singles if i not in internal]
        rt["original_non_internal_single_chars"] += len(rest)
        rt["original_non_internal_single_chars_left_alone"] += sum(back[i] == t[i] for i in rest)
        # The hard case on its own: s, quote, space. A double quote there was a closing
        # mark. A single quote there, inside a paragraph's open double quotation and with
        # no other single quotation mark before it, was a possessive inside speech.
        for i in range(1, len(t) - 1):
            if t[i - 1] not in "sS" or not t[i + 1].isspace() or t[i + 1] == "\n":
                continue
            if t[i] == '"':
                rule["closing_marks"] += 1
                rule["closing_marks_converted"] += back[i] == '"'
            elif t[i] == "'":
                before = t[t.rfind("\n", 0, i) + 1:i]
                if before.count('"') % 2 == 1 and not NON_INTERNAL_OPEN.search(before):
                    rule["possessives_in_speech"] += 1
                    rule["possessives_in_speech_kept"] += back[i] == "'"
        for i in pos:
            if back[i] != '"' and len(missed) < 40:
                missed.append({"id": b["id"], "around": u[max(0, i - 50):i + 30]})
        for i in rest:
            if back[i] != t[i] and len(overdone) < 25:
                overdone.append({"id": b["id"], "around": u[max(0, i - 50):i + 30]})
    # Text for reading at the terminal (--show-decisions). It is not saved.
    r["text"] = {"marks_not_restored": missed, "original_single_marks_converted": overdone}
    return r


def check_placebo(name, base_docs, new_docs):
    """Checks for a placebo edit of the ASCII double quotation marks."""
    r = {"n_docs": len(base_docs), "n_changed_docs": 0, "ascii_double_marks": 0, "characters_edited": 0,
         "docs_without_ascii_double": 0, "docs_without_ascii_double_identical": 0,
         "single_quote_chars_untouched": True}
    wanted = {
        "xsum_test_dcurly": ('"', "“”"), "xsum_test_scurly": ('"', "‘’"),
        "xsum_test_semi": (",", ";"), "xsum_test_semi_doc": (",", ";"),
    }
    r["only_the_intended_characters_changed"] = True
    for b, v in zip(base_docs, new_docs):
        t, u = b["text"], v["text"]
        marks = t.count('"')
        r["n_changed_docs"] += t != u
        r["ascii_double_marks"] += marks
        if marks == 0:
            r["docs_without_ascii_double"] += 1
            r["docs_without_ascii_double_identical"] += t == u
        if name == "xsum_test_nomarks":
            r["characters_edited"] += len(t) - len(u)
            r["only_the_intended_characters_changed"] &= u == "".join(ch for ch in t if ch != '"')
            continue
        pos = changed_positions(t, u)
        r["characters_edited"] += len(pos)
        old, new = wanted[name]
        r["only_the_intended_characters_changed"] &= all(t[i] in old and u[i] in new for i in pos)
        r["single_quote_chars_untouched"] &= all(t[i] == u[i] for i, ch in enumerate(t) if ch in SINGLE)
    return r


def check_fold(base_docs, new_docs):
    r = {"n_docs": len(base_docs), "n_changed_docs": 0, "characters_edited": 0,
         "only_curly_single_became_straight": True, "curly_single_left": 0}
    for b, v in zip(base_docs, new_docs):
        t, u = b["text"], v["text"]
        pos = changed_positions(t, u)
        r["n_changed_docs"] += bool(pos)
        r["characters_edited"] += len(pos)
        r["only_curly_single_became_straight"] &= all(t[i] in "‘’" and u[i] == "'" for i in pos)
        r["curly_single_left"] += sum(ch in "‘’" for ch in u)
    return r


def check_repair(base_docs, new_docs, offsets):
    r = {"n_docs": len(base_docs), "n_changed_docs": 0, "spaces_removed": 0,
         "length_drop_equals_offsets": True, "only_spaces_before_full_stops_removed": True,
         "space_full_stop_left_in_text": 0}
    for b, v in zip(base_docs, new_docs):
        t, u = b["text"], v["text"]
        pos = offsets[article_key(b["id"])]
        r["n_changed_docs"] += t != u
        r["spaces_removed"] += len(pos)
        r["length_drop_equals_offsets"] &= len(t) - len(u) == len(pos)
        keep = set(pos)
        r["only_spaces_before_full_stops_removed"] &= (
            all(t[i:i + 2] == " ." for i in pos)
            and "".join(ch for i, ch in enumerate(t) if i not in keep) == u
        )
        r["space_full_stop_left_in_text"] += u.count(" .")
    return r


def back_and_forth(rep_docs, s2d_docs):
    """' to " and back on Daily Mail text. Exact only where the text had no double or curly quote."""
    r = {"docs_without_double_or_curly": 0, "docs_restored_exactly": 0}
    for b, v in zip(rep_docs, s2d_docs):
        t = b["text"]
        if any(ch in DOUBLE or ch in "‘’" for ch in t):
            continue
        r["docs_without_double_or_curly"] += 1
        r["docs_restored_exactly"] += double_to_single(v["text"]) == t
    return r


def snippets(base_docs, new_docs, width=110):
    """Before and after around the first change, for the documents in EXAMPLE_IDS."""
    out = []
    for b, v in zip(base_docs, new_docs):
        t, u = b["text"], v["text"]
        if b["id"] not in EXAMPLE_IDS or t == u:
            continue
        i = next(k for k, (x, y) in enumerate(zip(t, u)) if x != y)
        lo = max(0, i - 20)
        out.append({"id": b["id"], "before": t[lo:lo + width], "after": u[lo:lo + width]})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--examples", action="store_true", help="print the before/after snippets of my example documents")
    ap.add_argument("--show-decisions", action="store_true",
                    help="print the classifier's doubtful cases for reading (they are not saved)")
    args = ap.parse_args()

    built, offsets = build()
    report = {"offsets_file_sha256": sha256_file(OFFSETS), "offsets_json_sha256": OFFSETS_SHA256,
              "variants": {}, "checks": {}}
    for name, (base, docs) in built.items():
        report["variants"][name] = {
            "n": len(docs),
            "n_changed": sum(d["changed"] for d in docs),
            "changed_ids": [d["id"] for d in docs if d["changed"]],
            "sha256": sha256_file(VARIANTS / f"{name}.jsonl"),
        }
    for split in ("cnn_test", "dm_test"):
        report["checks"][f"{split}_rep"] = check_repair(*built[f"{split}_rep"], offsets)
        report["checks"][f"{split}_rep_s2d"] = check_s2d(*built[f"{split}_rep_s2d"])
        report["checks"][f"{split}_rep_s2d"]["back_and_forth"] = back_and_forth(*built[f"{split}_rep_s2d"])
    for split in ("xsum_test", "cal"):
        report["checks"][f"{split}_d2s"] = check_d2s(*built[f"{split}_d2s"])
    for name in PLACEBOS:
        report["checks"][name] = check_placebo(name, *built[name])
    report["checks"]["dm_test_rep_s2d_fold"] = check_fold(*built["dm_test_rep_s2d_fold"])
    decisions = {name: c.pop("text") for name, c in report["checks"].items() if "text" in c}
    report["examples"] = {name: snippets(*built[name]) for name in PARENT if name.endswith(("_s2d", "_d2s"))}

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)

    for name, v in report["variants"].items():
        print(f"{name:22s} changed {v['n_changed']:4d} of {v['n']}")
    for name, c in report["checks"].items():
        short = {k: v for k, v in c.items() if not isinstance(v, (list, dict))}
        print(name, json.dumps(short))
        if "round_trip" in c:
            print("  round trip", json.dumps(c["round_trip"]))
        if "labels" in c:
            print("  labels", json.dumps(c["labels"]), "back and forth", json.dumps(c["back_and_forth"]))
    if args.examples:
        for name, rows in report["examples"].items():
            print(f"\n== {name}")
            for row in rows:
                print(row["id"], "\n  before:", row["before"].replace("\n", " / "), "\n  after: ", row["after"].replace("\n", " / "))
    if args.show_decisions:
        for name, groups in decisions.items():
            for kind, rows in groups.items():
                print(f"\n== {name}: {kind}")
                for row in rows:
                    print(" ", row["id"], repr(row.get("around") or row.get("before")))
    print("report:", REPORT)


if __name__ == "__main__":
    main()
