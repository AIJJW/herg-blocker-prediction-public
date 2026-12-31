"""Check a citation before it goes into the manuscript: does it exist, and does it say that?

Two citations were added to the draft from a literature feed and sat there unverified
for two days. Both turned out to be real, which was luck rather than process: a
fabricated reference carries a plausible author list, a plausible journal and a
well-formed DOI, and nothing about reading it reveals the difference. This script is
the step that was missing between the feed and the draft.

It runs three gates and prints one verdict per citation.

  Gate A  EXISTS      the identifier resolves, and title, authors, year and venue
                      match what the draft claims, against Crossref (the registrant
                      of publisher DOIs), DataCite (arXiv, Zenodo, Research Square)
                      and OpenAlex, with doi.org resolution as the final check.
  Gate B  SUPPORTED   each claim the draft makes about the paper is checked against
                      the abstract, word by word for the words it shares.
  Gate C  GRADE       what may be written on that basis.

The grades, and why the middle one exists:

  CITABLE         identifier and metadata agree across sources, and every claim is
                  carried by the abstract.
  NEEDS_FULLTEXT  the paper is real and its metadata agree, but at least one claim
                  cannot be settled from an abstract. Two kinds never can, and the
                  script detects both rather than trusting a reader to notice:
                  a direct quotation, which is wrong if one word is wrong, and a
                  negative claim ("the paper nowhere reports X"), which no abstract
                  can establish. These are held, not failed: get the full text.
  FAIL            the identifier does not resolve, or a metadata field contradicts
                  the draft. Nothing from this citation goes in.

A claim held for the full text is released by reading the full text, not by arguing
about it. Record that in the citation's `verified` map: the claim's text mapped to how
it was checked, e.g. "JCIM PDF p.11610, 2026-12-31: eight datasets listed, Karim the
eighth". The gate then grades it CITABLE and prints the provenance, so the next run
does not re-open a question that has been settled. Anything not in that map is still
checked against the abstract, so adding a citation never silently waives a claim.

A citation is also flagged when two sources disagree about it. That is not pedantry:
SciSpace lists the third author of 10.1021/acs.jcim.6c03072 as Pedro Reis, where
Crossref and OpenAlex list Anastasia Pentina, Marina Garcia de Lomana and Alessandra
Roncaglioni. Crossref is the registrant and wins, but a draft that had copied the
other list would have been wrong with every field looking right.

Usage:
  python citation_gate.py                      # the manuscript's own citations, below
  python citation_gate.py --json               # machine-readable, for a feed
  python citation_gate.py --doi 10.1021/acs.jcim.6c03072 --claim "155 studies"

Needs: nothing outside the standard library (urllib, json). No API key.
Hosts:  api.crossref.org, api.openalex.org, doi.org, and api.datacite.org where the
        network allows it. A registry that cannot be reached is skipped, not guessed:
        the verdict then rests on the ones that answered, and a DOI no reachable
        registry holds is reported as unverified rather than as fabricated.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

TIMEOUT = 45
RETRIES = 3

# A generic client string: this script must not announce whose manuscript it checks.
UA = "citation-gate/1.0 (+https://github.com/AIJJW/herg-blocker-prediction-public)"


# --- the citations this manuscript makes, and what it claims each one says ----------
# Add an entry per citation the draft relies on. `claims` are the draft's own
# assertions about the paper, in the draft's words.

MANUSCRIPT_CITATIONS = [
    {
        "key": "ToxLens",
        "doi": "10.48550/arxiv.2608.30472",
        "authors": ["Strømme", "de Sá", "Ascher"],
        "year": 2026,
        "venue": "arXiv",
        "title": "ToxLens: a reproducible graph-learning framework for leakage-aware, "
                 "uncertainty-calibrated molecular toxicity prediction",
        "claims": [
            "eleven endpoints including hERG inhibition",
            "a leakage-aware split produced by sphere-exclusion filtering and "
            "UMAP-HDBSCAN clustering",
            "with an applicability-domain analysis beside it",
        ],
    },
    {
        "key": "Iwan2026",
        "doi": "10.1021/acs.jcim.6c03072",
        "authors": ["Iwan", "Grisoni", "Pentina", "Garcia de Lomana", "Roncaglioni"],
        "year": 2026,
        "venue": "Journal of Chemical Information and Modeling",
        "title": "25 Years of Cardiac Ion Channel QSAR: From hERG Dominance to "
                 "Multi-Channel Modeling",
        "claims": [
            "a survey of 155 ligand-based cardiac ion channel modelling studies "
            "published between 2001 and mid-2026",
            "finds no discernible improvement in reported performance attributable "
            "to methodological advances",
            "lists the Karim dataset among the eight curated hERG collections",
            'holds that these "reproduce rather than resolve the lack of '
            'standardized evaluation"',
            "no overlap figure for hERG_Karim, or for any other hERG benchmark, "
            "appears anywhere in it",
        ],
        # Settled against the publisher PDF on 2026-12-31. Three of these can never
        # be settled from an abstract, which is why the gate held them.
        "verified": {
            "lists the Karim dataset among the eight curated hERG collections":
                "p.11610: 'For hERG, these include those of Doddareddy, Didziapetris, "
                "Cai, Munawar, Negami, Siramshetty, Ryu, and Karim' - eight, Karim the "
                "eighth; its ref 84 is the CardioTox paper hERG_Karim derives from",
            'holds that these "reproduce rather than resolve the lack of '
            'standardized evaluation"':
                "p.11611, word for word: 'These datasets, however, reproduce rather "
                "than resolve the lack of standardized evaluation.'",
            "no overlap figure for hERG_Karim, or for any other hERG benchmark, "
            "appears anywhere in it":
                "full text searched for overlap, leakage, duplicate, contamination, "
                "redundancy and for 13445, 12620 and 825: no hit in the body, the only "
                "'deduplication' being a note on ChEMBL counts. TDC is never mentioned",
        },
    },
    {
        "key": "Arab2024",
        "doi": "10.1021/acs.jcim.3c01301",
        "authors": ["Arab", "Egghe", "Laukens", "Chen", "Barakat", "Bittremieux"],
        "year": 2024,  # print issue; Crossref dates it 2023 online, inside the ±1 window
        "venue": "Journal of Chemical Information and Modeling",
        "title": "Benchmarking of Small Molecule Feature Representations for hERG, "
                 "Nav1.5, and Cav1.2 Cardiotoxicity Prediction",
        "claims": [
            "the CardioTox training data overlaps their hERG-70 evaluation set by "
            "40 per cent and their hERG-60 set by 68 per cent",
            "anticipated a positive bias in the figures CardioTox reports on those "
            "sets, and named it data leakage",
            "it does not mention the three external test sets of the CardioTox "
            "study, the TDC release, or any relation between them",
        ],
        # Settled against the publisher PDF on 2026-12-31.
        "verified": {
            "the CardioTox training data overlaps their hERG-70 evaluation set by "
            "40 per cent and their hERG-60 set by 68 per cent":
                "section 3.2.1, word for word: 'the training data used to construct "
                "the CardioTox model had a 40% overlap with the hERG-70 data set and "
                "a 68% overlap with the hERG-60 data set'",
            "anticipated a positive bias in the figures CardioTox reports on those "
            "sets, and named it data leakage":
                "section 3.2.1: 'we anticipate that there is a positive bias in these "
                "evaluation results for CardioTox'; section 4 calls it 'the data "
                "leakage by CardioTox observed in the Section 3.2.1'. The draft read "
                "'inferred' where the paper says 'anticipate': corrected",
            "it does not mention the three external test sets of the CardioTox "
            "study, the TDC release, or any relation between them":
                "full text searched: no hit for TDC, Therapeutics Data Commons, or "
                "External Test-1/-2/-3. hERG-70 and hERG-60 are the authors' own "
                "evaluation sets, cut at 0.7 and 0.6 Tanimoto to their development set",
        },
    },
    {
        "key": "Karim2021-CardioTox",
        "doi": "10.1186/s13321-021-00541-z",
        "authors": ["Karim", "Lee", "Balle", "Sattar"],
        "year": 2021,
        "venue": "Journal of Cheminformatics",
        "title": "CardioTox net: a robust predictor for hERG channel blockade based "
                 "on deep learning meta-feature ensembles",
        "claims": [
            "the archive contains 12,620 rows with 6,643 blockers and 5,977 "
            "non-blockers",
            "the published table reports external test set III as 30 blockers and "
            "710 non-blockers, whereas the distributed file contains 34 and 706",
            "the positive predictive value reported for that set, 0.113, is "
            "recovered by 34 and not by 30",
            "the reported NPV of 0.986 and MCC of 0.220 are recovered by 34 and not "
            "by 30, so three of the reported metrics agree on the same reading",
        ],
        # Settled against the PMC full text (PMC8365955) on 2026-12-31, with the
        # arithmetic recomputed from the paper's own reported sensitivity and
        # specificity. Table 1 is typeset as inline formulas, so its counts have to
        # be read out of the tex-math, not the rendered cell text.
        "verified": {
            "the archive contains 12,620 rows with 6,643 blockers and 5,977 "
            "non-blockers":
                "Table 1 gives the training set as 6643 blockers, 5977 non-blockers, "
                "12620 total, which is exactly what the distributed archive holds",
            "the published table reports external test set III as 30 blockers and "
            "710 non-blockers, whereas the distributed file contains 34 and 706":
                "Table 1 reads 30 / 710 / 740 for Test set-III; the released file "
                "holds 34 / 706 / 740. Test sets I and II agree with the table "
                "(30/14/44 and 11/30/41), so the discrepancy is confined to III - and "
                "Test set-I's blocker count is itself 30, which is where a "
                "transcription error would have come from",
            "the positive predictive value reported for that set, 0.113, is "
            "recovered by 34 and not by 30":
                "Table 4 reports SEN 0.794 and SPE 0.698 for CardioTox on Test "
                "set-III. 34/706 gives TP 27, FP 213, so PPV 27/240 = 0.113; 30/710 "
                "gives TP 24, FP 214, so PPV 24/238 = 0.101. Reported: 0.113",
            "the reported NPV of 0.986 and MCC of 0.220 are recovered by 34 and not "
            "by 30, so three of the reported metrics agree on the same reading":
                "same two confusion matrices: 34/706 gives NPV 493/500 = 0.986 and "
                "MCC 0.2202; 30/710 gives NPV 496/502 = 0.988 and MCC 0.2105. "
                "Table 4 reports NPV 0.986 and MCC 0.220, so all three of PPV, NPV "
                "and MCC land on 34 and none on 30",
        },
    },
    {
        "key": "Khan2026",
        "doi": "10.21203/rs.3.rs-11894291/v1",
        "authors": ["Khan", "Khalid", "Ali", "Wahid", "Zhang"],
        "year": 2026,
        "venue": "Research Square",
        "title": "Beyond structural similarity in molecular machine learning: "
                 "evidence from ADMET benchmarks",
        "claims": [
            "scaffold-based evaluation does not explicitly assess transfer across "
            "reporting sources",
            "compares scaffold holdout against source holdout on hERG inhibition "
            "among other endpoints",
        ],
        "verified": {
            "compares scaffold holdout against source holdout on hERG inhibition "
            "among other endpoints":
                "abstract: 'whether close training analogues yield comparable "
                "predictive performance under scaffold and source holdout across "
                "three ChEMBL_37 regression endpoints: hERG inhibition, "
                "LogP-labelled lipophilicity and reported solubility'",
        },
    },
    {
        "key": "CardioSafe2026",
        "doi": "10.64898/2026.05.06.723181",
        "authors": ["Jovanovi", "Weidener", "Brki"],
        "year": 2026,
        "venue": "bioRxiv",
        "title": "CardioSafe: Multi-task prediction of cardiac ion channel activity "
                 "with reverse-leak audited benchmarking",
        "claims": [
            "22 per cent of their Nav1.5 test compounds and 21 per cent of their "
            "Cav1.2 test compounds were present in a comparator's training set",
            "92 per cent of them as exact compound matches",
            "a comparison the authors describe as statistically inconclusive became "
            "a significant lead once the contaminated compounds were removed",
        ],
        "verified": {
            "a comparison the authors describe as statistically inconclusive became "
            "a significant lead once the contaminated compounds were removed":
                "abstract, in two sentences: 'on the smaller Nav1.5 and Cav1.2 heads "
                "the standard evaluation is statistically inconclusive' and 'after "
                "removing these contaminated compounds, CardioSafe's lead on Nav1.5 "
                "and Cav1.2 also reaches statistical significance'",
        },
    },
    # The four references added to the bibliography. Checked for existence and for
    # author, title, venue and year; the draft makes no claim about their contents
    # beyond what it cites them for.
    {
        "key": "Huang2021-TDC",
        "doi": "10.48550/arxiv.2102.09548",
        "authors": ["Huang", "Fu", "Gao", "Zhao", "Roohani", "Leskovec", "Zitnik"],
        "year": 2021,
        "venue": "arXiv",
        "title": "Therapeutics Data Commons: Machine Learning Datasets and Tasks for "
                 "Drug Discovery and Development",
        "claims": [],
    },
    {
        "key": "HanleyMcNeil1982",
        "doi": "10.1148/radiology.143.1.7063747",
        "authors": ["Hanley", "McNeil"],
        "year": 1982,
        "venue": "Radiology",
        "title": "The meaning and use of the area under a receiver operating "
                 "characteristic (ROC) curve",
        "claims": [],
    },
    {
        "key": "BemisMurcko1996",
        "doi": "10.1021/jm9602928",
        "authors": ["Bemis", "Murcko"],
        "year": 1996,
        "venue": "Journal of Medicinal Chemistry",
        "title": "The Properties of Known Drugs. 1. Molecular Frameworks",
        "claims": [],
    },
    {
        "key": "Wang2016",
        "doi": "10.1021/acs.molpharmaceut.6b00471",
        "authors": ["Wang", "Sun", "Liu", "Li", "Hou"],
        "year": 2016,
        "venue": "Molecular Pharmaceutics",
        "title": "ADMET Evaluation in Drug Discovery. 16. Predicting hERG Blockers by "
                 "Combining Multiple Pharmacophores and Machine Learning Approaches",
        "claims": [],
    },
]


# --- fetching -----------------------------------------------------------------------


def get(url: str, accept: str = "application/json") -> tuple[int, bytes]:
    """GET with retries. Returns (status, body); status 0 means the host never answered."""
    request = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": accept})
    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < RETRIES - 1:
                time.sleep(2 * (attempt + 1))
                continue
            return exc.code, b""
        except Exception:
            if attempt < RETRIES - 1:
                time.sleep(2 * (attempt + 1))
                continue
            return 0, b""
    return 0, b""


def get_json(url: str) -> dict | None:
    status, body = get(url)
    if status != 200 or not body:
        return None
    try:
        return json.loads(body)
    except ValueError:
        return None


def resolves(doi: str) -> str | None:
    """Follow doi.org. Returns the landing URL, or None if the DOI is not registered."""
    request = urllib.request.Request(
        "https://doi.org/" + urllib.parse.quote(doi), headers={"User-Agent": UA}
    )

    class _Stop(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            raise _Found(newurl)

    class _Found(Exception):
        def __init__(self, url):
            self.url = url

    opener = urllib.request.build_opener(_Stop)
    try:
        with opener.open(request, timeout=TIMEOUT) as response:
            return response.url
    except _Found as found:
        return found.url
    except urllib.error.HTTPError as exc:
        return None if exc.code == 404 else "(unresolved: HTTP %d)" % exc.code
    except Exception:
        return None


# --- the three registries -----------------------------------------------------------


@dataclass
class Record:
    source: str
    title: str = ""
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    venue: str = ""
    abstract: str = ""


def from_crossref(doi: str) -> Record | None:
    data = get_json("https://api.crossref.org/works/" + urllib.parse.quote(doi))
    if not data or "message" not in data:
        return None
    m = data["message"]
    issued = (m.get("issued") or {}).get("date-parts") or [[None]]
    return Record(
        source="Crossref",
        title=(m.get("title") or [""])[0],
        authors=[f"{a.get('given', '')} {a.get('family', '')}".strip()
                 for a in m.get("author", [])],
        year=issued[0][0] if issued and issued[0] else None,
        venue=(m.get("container-title") or [""])[0],
        abstract=re.sub(r"<[^>]+>", " ", m.get("abstract") or ""),
    )


def from_datacite(doi: str) -> Record | None:
    """arXiv, Zenodo and Research Square DOIs are registered here, not with Crossref."""
    data = get_json("https://api.datacite.org/dois/" + urllib.parse.quote(doi))
    if not data or "data" not in data:
        return None
    a = data["data"].get("attributes", {})
    titles = a.get("titles") or [{}]
    descriptions = [d.get("description", "") for d in (a.get("descriptions") or [])
                    if d.get("descriptionType") in (None, "Abstract")]
    return Record(
        source="DataCite",
        title=titles[0].get("title", ""),
        authors=[c.get("name") or f"{c.get('givenName','')} {c.get('familyName','')}".strip()
                 for c in (a.get("creators") or [])],
        year=a.get("publicationYear"),
        venue=a.get("publisher") if isinstance(a.get("publisher"), str)
              else (a.get("publisher") or {}).get("name", ""),
        abstract=" ".join(descriptions),
    )


def from_openalex(doi: str) -> Record | None:
    data = get_json("https://api.openalex.org/works/doi:" + urllib.parse.quote(doi))
    if not data or data.get("error") or not data.get("id"):
        return None
    inverted = data.get("abstract_inverted_index") or {}
    positions: dict[int, str] = {}
    for word, places in inverted.items():
        for place in places:
            positions[place] = word
    source = ((data.get("primary_location") or {}).get("source") or {})
    return Record(
        source="OpenAlex",
        title=data.get("title") or "",
        authors=[a["author"].get("display_name", "") for a in data.get("authorships", [])],
        year=data.get("publication_year"),
        venue=source.get("display_name") or "",
        abstract=" ".join(positions[k] for k in sorted(positions)),
    )


# --- comparison ---------------------------------------------------------------------


def fold(text: str) -> str:
    """Lowercase, strip accents and punctuation: Strømme and Stromme must compare equal."""
    decomposed = unicodedata.normalize("NFKD", text or "")
    stripped = "".join(c for c in decomposed if not unicodedata.combining(c))
    stripped = stripped.replace("ø", "o").replace("Ø", "O").replace("ß", "ss")
    return re.sub(r"[^a-z0-9 ]+", " ", stripped.lower())


# A draft writes "eleven endpoints" where an abstract writes "11 toxicity endpoints".
# Without this the comparison reports a mismatch that is only a spelling difference.
NUMBER_WORDS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11",
    "twelve": "12", "twenty": "20", "thirty": "30", "fifty": "50", "hundred": "100",
}
# British and American spellings of the words this field uses most.
SPELLING = {
    "modelling": "modeling", "modelled": "modeled", "standardised": "standardized",
    "normalised": "normalized", "analyse": "analyze", "analysed": "analyzed",
    "behaviour": "behavior", "per": "per", "cent": "percent", "percentage": "percent",
}


def words(text: str) -> list[str]:
    out = []
    for w in fold(text).split():
        if not w:
            continue
        out.append(NUMBER_WORDS.get(w, SPELLING.get(w, w)))
    return out


STOP = {
    "a", "an", "and", "the", "of", "to", "in", "on", "for", "by", "with", "that",
    "this", "these", "those", "it", "its", "is", "are", "was", "were", "be", "been",
    "as", "at", "or", "from", "than", "their", "them", "they", "which", "has", "have",
}


def title_matches(claimed: str, found: str) -> tuple[bool, float]:
    a, b = set(words(claimed)) - STOP, set(words(found)) - STOP
    if not a or not b:
        return False, 0.0
    overlap = len(a & b) / len(a | b)
    return overlap >= 0.6, overlap


def authors_match(claimed: list[str], found: list[str]) -> tuple[bool, list[str]]:
    """Every surname the draft gives must appear among the record's authors."""
    haystack = fold(" ; ".join(found))
    missing = [name for name in claimed if fold(name).strip() not in haystack]
    return not missing, missing


# claims an abstract can never settle
QUOTE = re.compile(r'[""\u201c\u201d"]([^""\u201c\u201d"]{8,})[""\u201c\u201d"]')

# A claim about what a paper does NOT contain. Only this kind is unsettleable from an
# abstract, and it has to be told apart from a paper's own null finding, which an
# abstract reports perfectly well ("found no discernible improvements"). The marker is
# scope: the claim must range over the whole paper ("anywhere in it", "nowhere").
NEGATIVE = re.compile(
    r"\b(no|none|nowhere|never|not|neither|nothing|absent)\b[^.]{0,100}?"
    r"\b(appear|appears|mention|mentions|discuss|discusses|state|states|contain|contains)\b",
    re.I,
)
SCOPE = re.compile(
    r"\b(anywhere|nowhere|throughout|in it|in the paper|in the whole|at all|"
    r"any(where)? in)\b", re.I,
)


def claim_supported(claim: str, abstract: str) -> tuple[str, str]:
    """Returns (verdict, why). Verdicts: supported, unsupported, needs_fulltext."""
    if not abstract:
        return "needs_fulltext", "no abstract available from any source"

    quoted = QUOTE.search(claim)
    if quoted:
        phrase = quoted.group(1)
        if fold(phrase) in fold(abstract):
            return "supported", f'quotation found in the abstract: "{phrase}"'
        return "needs_fulltext", (
            f'direct quotation not in the abstract: "{phrase}" — a quotation is wrong '
            "if one word is wrong, so this needs the full text"
        )

    if NEGATIVE.search(claim) and SCOPE.search(claim):
        return "needs_fulltext", (
            "claim about what the paper nowhere contains: an abstract cannot "
            "establish absence across a whole paper"
        )

    content = [w for w in words(claim) if w not in STOP]
    if not content:
        return "needs_fulltext", "claim has no checkable content words"
    haystack = set(words(abstract))
    hits = [w for w in content if w in haystack]
    ratio = len(hits) / len(content)

    numbers = [w for w in content if re.fullmatch(r"\d[\d.]*", w)]
    missing_numbers = [n for n in numbers if n not in haystack]
    if missing_numbers:
        return "needs_fulltext", (
            "figures not in the abstract: " + ", ".join(missing_numbers)
        )
    if ratio >= 0.75:
        return "supported", f"{len(hits)}/{len(content)} content words in the abstract"
    return "needs_fulltext", (
        f"only {len(hits)}/{len(content)} content words in the abstract"
    )


# --- the gates ----------------------------------------------------------------------


def check(citation: dict) -> dict:
    doi = citation["doi"]
    out: dict = {"key": citation.get("key") or doi, "doi": doi,
                 "notes": [], "claims": [], "grade": "FAIL"}

    records = [r for r in (from_crossref(doi), from_datacite(doi), from_openalex(doi)) if r]
    landing = resolves(doi)
    out["resolves_to"] = landing

    if not citation.get("title") and not citation.get("authors"):
        out["notes"].append(
            "no title or authors given, so only existence and the claims were checked"
        )
    if not records:
        out["notes"].append("no registry (Crossref, DataCite, OpenAlex) holds this DOI")
        if not landing:
            out["notes"].append("doi.org does not resolve it either — treat as fabricated")
        return out
    if not landing:
        out["notes"].append("doi.org does not resolve this DOI")
        return out

    # Crossref is the registrant for publisher DOIs; DataCite for arXiv and repositories.
    primary = next((r for r in records if r.source == "Crossref"), None) or records[0]
    out["primary_source"] = primary.source
    out["found"] = {"title": primary.title, "authors": primary.authors,
                    "year": primary.year, "venue": primary.venue}

    # A field the caller did not give is not a field that disagrees: checking it
    # against an empty string reported every --doi lookup as a mismatch.
    ok_title, overlap = (True, 1.0)
    if citation.get("title"):
        ok_title, overlap = title_matches(citation["title"], primary.title)
    if not ok_title:
        out["notes"].append(
            f"TITLE MISMATCH ({overlap:.0%} overlap): draft says {citation['title']!r}, "
            f"{primary.source} says {primary.title!r}"
        )
    ok_authors, missing = authors_match(citation["authors"], primary.authors)
    if not ok_authors:
        out["notes"].append(
            "AUTHOR MISMATCH: not in " + primary.source + ": " + ", ".join(missing)
        )
    ok_year = (not citation.get("year") or primary.year is None
               or abs(primary.year - citation["year"]) <= 1)
    if not ok_year:
        out["notes"].append(
            f"YEAR MISMATCH: draft says {citation['year']}, {primary.source} says {primary.year}"
        )
    ok_venue = (not citation.get("venue") or not primary.venue
                or bool(set(words(citation["venue"])) & set(words(primary.venue))))
    if not ok_venue:
        out["notes"].append(
            f"VENUE MISMATCH: draft says {citation['venue']!r}, "
            f"{primary.source} says {primary.venue!r}"
        )

    # Cross-source disagreement: real, and invisible in any single source.
    for other in records:
        if other is primary:
            continue
        _, missing_here = authors_match(citation["authors"], other.authors)
        if missing_here and not missing:
            out["notes"].append(
                f"SOURCES DISAGREE: {other.source} does not list "
                + ", ".join(missing_here)
                + f" — {primary.source} does. Going by {primary.source}."
            )

    if not (ok_title and ok_authors and ok_year and ok_venue):
        return out  # FAIL

    abstract = max((r.abstract for r in records), key=len, default="")
    out["abstract_chars"] = len(abstract)
    recorded = citation.get("verified") or {}
    for claim in citation.get("claims", []):
        if claim in recorded:
            out["claims"].append({"claim": claim, "verdict": "supported",
                                  "why": "full text: " + recorded[claim]})
            continue
        verdict, why = claim_supported(claim, abstract)
        out["claims"].append({"claim": claim, "verdict": verdict, "why": why})

    if any(c["verdict"] == "unsupported" for c in out["claims"]):
        out["grade"] = "FAIL"
    elif any(c["verdict"] == "needs_fulltext" for c in out["claims"]):
        out["grade"] = "NEEDS_FULLTEXT"
    else:
        out["grade"] = "CITABLE"
    return out


MARK = {"CITABLE": "[OK]  ", "NEEDS_FULLTEXT": "[HOLD]", "FAIL": "[FAIL]"}
CLAIM_MARK = {"supported": "  ok  ", "needs_fulltext": " hold ", "unsupported": " FAIL "}


def report(result: dict) -> None:
    print(f"{MARK[result['grade']]} {result['key']}  ({result['doi']})")
    if result.get("found"):
        f = result["found"]
        print(f"        {f['title']}")
        print(f"        {', '.join(f['authors'][:6])}"
              + (" et al." if len(f["authors"]) > 6 else ""))
        print(f"        {f['venue']} ({f['year']})  via {result.get('primary_source')}")
    if result.get("resolves_to"):
        print(f"        resolves to {result['resolves_to']}")
    for note in result["notes"]:
        print(f"        ! {note}")
    for c in result["claims"]:
        print(f"      {CLAIM_MARK[c['verdict']]} {c['claim'][:88]}")
        print(f"             {c['why']}")
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--doi", help="check one DOI instead of the manuscript's list")
    parser.add_argument("--title", default="", help="the title the draft gives")
    parser.add_argument("--author", action="append", default=[],
                        help="a surname the draft gives; repeatable")
    parser.add_argument("--year", type=int, default=0)
    parser.add_argument("--venue", default="")
    parser.add_argument("--claim", action="append", default=[],
                        help="an assertion the draft makes about it; repeatable")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args()

    if args.doi:
        citations = [{
            "key": args.doi, "doi": args.doi, "title": args.title,
            "authors": args.author, "year": args.year or 0,
            "venue": args.venue, "claims": args.claim,
        }]
    else:
        citations = MANUSCRIPT_CITATIONS

    results = [check(c) for c in citations]

    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
    else:
        for r in results:
            report(r)
        tally = {g: sum(1 for r in results if r["grade"] == g)
                 for g in ("CITABLE", "NEEDS_FULLTEXT", "FAIL")}
        print(f"citable {tally['CITABLE']} | "
              f"needs full text {tally['NEEDS_FULLTEXT']} | "
              f"failed {tally['FAIL']}")

    # Non-zero exit if anything must not be cited as it stands: usable in CI.
    return 1 if any(r["grade"] == "FAIL" for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
