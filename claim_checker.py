"""Page-grounded claim assessment over local document collections."""
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

from agent_runtime import Lab, Tool, ToolError, main, refs, text

ROOT = Path(__file__).resolve().parent
SETTINGS = json.loads((ROOT / "fixtures/settings.json").read_text())
LABELS = ("supported", "contradicted", "mixed", "insufficient")
IDS = [f"p{index + 1:02}" for index in range(len(SETTINGS) * len(LABELS))]


@dataclass(frozen=True)
class Page:
    document: str
    page: int
    title: str
    text: str

    @property
    def ref(self):
        return f"{self.document}@{self.page}"


def tokenize(value):
    return re.findall(r"[a-z0-9]+", value.casefold())


class Retriever:
    def __init__(self, pages):
        self.pages = {page.ref: page for page in pages}
        if len(self.pages) != len(pages):
            raise ValueError("document/page references must be unique")
        self.counts = {page.ref: Counter(tokenize(f"{page.title} {page.text}")) for page in pages}
        self.frequencies = Counter(token for counts in self.counts.values() for token in counts)
        self.mean_length = sum(sum(counts.values()) for counts in self.counts.values()) / len(self.counts)
        self.read = set()
        self.matches = set()

    def search(self, query):
        terms = set(tokenize(query))
        if not terms:
            raise ToolError("Provide a query with searchable terms.")
        scored = []
        for ref, counts in self.counts.items():
            length = sum(counts.values())
            norm = 1.2 * (.25 + .75 * length / self.mean_length)
            score = 0.0
            for term in sorted(terms.intersection(counts)):
                frequency = self.frequencies[term]
                inverse = math.log1p((len(self.pages) - frequency + .5) / (frequency + .5))
                score += inverse * counts[term] * 2.2 / (counts[term] + norm)
            if score:
                scored.append((score, ref))
        self.read.add("search-record")
        scored.sort(key=lambda item: (-item[0], item[1]))
        self.matches.update(ref for _, ref in scored[:5])
        return {"ref": "search-record", "pages": [{"id": ref, "title": self.pages[ref].title,
                 "snippet": self.pages[ref].text[:145]} for _, ref in scored[:5]]}

    def read_page(self, page_id):
        if "search-record" not in self.read:
            raise ToolError("Search before reading candidate pages.")
        if page_id not in self.matches:
            raise ToolError("Read a page ID returned from search.")
        page = self.pages[page_id]
        self.read.add(page.ref)
        return {"ref": page.ref, "title": page.title, "page": page.page, "text": page.text}

    def available(self, _session):
        if "search-record" not in self.read or not self.matches:
            return {"search": {}}
        unread = self.matches - self.read
        if unread:
            return {"read_page": {"page_id": unread}}
        return {"finish": {"pages": self.read - {"search-record"}}}

    def finish(self, verdict, pages, rationale):
        if "search-record" not in self.read or not set(pages).issubset(self.read - {"search-record"}):
            raise ToolError("Cite only exact page IDs returned by read_page.")
        if len(pages) < 1 or verdict == "mixed" and len(pages) < 2:
            raise ToolError("Cite at least one read page, or two distinct pages for mixed.")
        return {"verdict": verdict, "evidence": ["search-record", *pages], "rationale": rationale}


def dataset(index):
    setting = SETTINGS[index // len(LABELS)]
    label = LABELS[index % len(LABELS)]
    system, metric, unit, condition, bound = (setting[key] for key in ("system", "metric", "unit", "condition", "bound"))
    wrong_regime = "unloaded configuration"
    first = bound + 13 if label == "contradicted" else bound - 17
    second = bound - 8 if label == "supported" else bound + 9
    regime = wrong_regime if label == "insufficient" else condition
    pages = []
    for document, page_number, lab, scenario, measured, tracked_metric in [
        ("report-alder", 2, "Alder", regime, first, metric),
        ("report-weir", 4, "Weir", regime, second, metric),
        ("report-depot", 3, "Depot", wrong_regime, bound-40, metric),
        ("report-field", 8, "Field", condition, bound-42, "request setup latency"),
    ]:
        page = Page(document, page_number, f"{lab} Lab measurement of {system}",
                    f"System: {system}. Condition: {scenario}. Metric: {tracked_metric}. "
                    f"Observed median: {measured} {unit}. Results are from a fictional benchmark.")
        pages.append(page)
    request = f"The median {metric} for {system} in the {condition} condition was below {bound} {unit}."
    return request, label, pages, condition, metric, bound


def reference_for(claim, condition, metric, bound):
    def run(session):
        records = session.require("search", query=claim)["pages"]
        observed, relevant = [], []
        opened = []
        for record in records:
            page = session.require("read_page", page_id=record["id"])
            opened.append(page["ref"])
            passage = page["text"]
            if f"Condition: {condition}." in passage and f"Metric: {metric}." in passage:
                measured = int(re.search(r"Observed median: (\d+)", passage)[1])
                observed.append(measured < bound)
                relevant.append(page["ref"])
        verdict = ("insufficient" if not observed else "mixed" if len(set(observed)) == 2
                   else "supported" if observed[0] else "contradicted")
        session.require("finish", verdict=verdict, pages=relevant or opened[:1],
                        rationale="Compared the correct condition and metric using the page-level measurements.")
    return run


def make_case(identifier, _config):
    user_claim, user_pages = _config.claim, _config.pages
    custom = user_claim is not None or user_pages is not None
    if custom:
        if (_config.mode != "demo" or _config.backend != "llm" or not user_claim or user_pages is None
            or not user_claim.strip() or len(user_claim) > 300):
            raise SystemExit("Use demo --backend llm with --pages and a claim of at most 300 characters.")
        try:
            pages = load_pages(user_pages)
            finder = Retriever(pages)
        except (OSError, ValueError, TypeError) as error:
            raise SystemExit(f"Could not load page records: {error}") from error
        claim, label = user_claim, None
        queries = text()
        reference = None
    else:
        claim, label, pages, condition, metric, bound = dataset(IDS.index(identifier))
        finder = Retriever(pages)
        queries = text([claim, f"{condition} {metric}"])
        reference = reference_for(claim, condition, metric, bound)

    def score(answer):
        if custom:
            return {"pass": bool(answer), "expected_verdict": None, "criterion": "valid citation receipt"}
        answer = answer or {}
        evidence = set(answer.get("evidence", []))
        verdict_ok = answer.get("verdict") == label
        evidence_ok = "search-record" in evidence and len(evidence) >= 2
        matching_refs = {"report-alder@2", "report-weir@4"}
        if label == "mixed":
            evidence_ok &= matching_refs.issubset(evidence)
        elif label in {"supported", "contradicted"}:
            evidence_ok &= bool(evidence & matching_refs)
        return {"pass": verdict_ok and evidence_ok, "verdict_ok": verdict_ok, "citation_ok": evidence_ok,
                "expected_verdict": label}

    benchmark_rules = (
        "Search for the claim, then inspect the returned pages. Match both the exact metric and condition. "
        "If none match, conclude insufficient. If both below-threshold and at-or-above-threshold estimates "
        "match, conclude mixed. Use supported for only below-threshold matches and contradicted for only "
        "at-or-above-threshold matches. Use pages to cite exact opened page IDs, including both sides for mixed."
    )
    custom_rules = (
        "Search for terms from the claim and open the returned pages. A page supports or contradicts a claim "
        "only if its evidence addresses the same subject and condition. Use insufficient if the pages do not address "
        "the claim, mixed when they genuinely disagree. Cite exact opened page IDs for any verdict."
    )
    return Lab(
        "Assess this claim using the local documents. Claim: " + claim,
        custom_rules if custom else benchmark_rules,
        [Tool("search", "Search the indexed passages using BM25; returns candidate page IDs and excerpts.",
              {"query": queries}, finder.search),
         Tool("read_page", "Open one of the returned pages and verify the measurement and conditions.",
              {"page_id": text(finder.pages)}, finder.read_page)],
        Tool("finish", "Submit a verdict and page-level evidence.",
             {"verdict": text(LABELS), "pages": refs(), "rationale": text()}, finder.finish),
        reference, score, available=finder.available,
    )


def load_pages(path):
    if path.stat().st_size > 32_768:
        raise ValueError("Page record JSON exceeds 32 KiB.")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not 1 <= len(data) <= 6:
        raise ValueError("Provide one to six page records.")
    pages = []
    for item in data:
        if not isinstance(item, dict) or item.keys() != {"document", "title", "page", "text"}:
            raise ValueError("Each page needs document, title, page and text fields.")
        page = Page(**item)
        if not isinstance(page.document, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,50}", page.document):
            raise ValueError("Use a short identifier for each document.")
        if type(page.page) is not int or not 1 <= page.page <= 99999:
            raise ValueError("Page numbers must be positive integers.")
        if not isinstance(page.title, str) or not page.title.strip() or len(page.title) > 160:
            raise ValueError("Provide a short title.")
        if not isinstance(page.text, str) or not tokenize(page.text) or len(page.text) > 900:
            raise ValueError("Provide searchable page text up to 900 characters.")
        pages.append(page)
    return pages


def extra_args(parser):
    parser.add_argument("--claim", help="claim to check on an unlabeled page collection")
    parser.add_argument("--pages", type=Path, help="JSON array of page-level texts for use with --claim")


if __name__ == "__main__":
    main(make_case, IDS, ["p01", "p02", "p03", "p04"], "Research Claim Checker", extra_args)
