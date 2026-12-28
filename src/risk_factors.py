"""Cut Item 1A (Risk Factors) out of a 10-K and split it into paragraphs."""
from __future__ import annotations

import re
import warnings

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

BLOCKS = ["p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"]
START = re.compile(r"^(part\s+i\W+)?item\s*1a\b", re.I)
# Any later heading ends the section: Constellation's report for 2023 puts Item 1A
# after Item 3, so waiting for Item 1B would miss it.
END = re.compile(r"^item\s*(1b|1c|[2-9]a?|1[0-6])\b", re.I)
FURNITURE = re.compile(r"^(\W*\d{1,3}\W*|table of contents|index|.{0,60}form 10-k.{0,40}|part i{1,2})$", re.I)
MIN_WORDS = 12


def blocks(html: bytes) -> list[str]:
    """Text of every innermost block element, in reading order."""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup.find_all(["ix:header", "script", "style"]):
        tag.decompose()
    out = []
    for element in soup.find_all(BLOCKS):
        if element.find(BLOCKS):
            continue
        text = re.sub(r"\s+", " ", element.get_text(" ")).strip()
        text = re.sub(r"\s+([.,;:)’])", r"\1", text)
        if text:
            out.append(text)
    return out


def item_1a(lines: list[str]) -> list[str]:
    """The longest stretch that opens with "Item 1A" and closes at the next item.

    The words also appear in the table of contents and in cross references; those
    stretches are short.
    """
    best: list[str] = []
    for i, line in enumerate(lines):
        if not START.match(line) or len(line) > 200:
            continue
        end = next((j for j in range(i + 1, len(lines))
                    if END.match(lines[j]) and len(lines[j]) < 200), None)
        if end and sum(map(len, lines[i:end])) > sum(map(len, best)):
            best = lines[i:end]
    return best


def join_page_breaks(lines: list[str]) -> list[str]:
    """Drop page numbers and running headers, and rejoin sentences they cut."""
    out: list[str] = []
    for line in lines:
        if FURNITURE.match(line):
            continue
        if out and re.search(r"[a-z,;]$", out[-1]) and re.match(r"[a-z(]", line):
            out[-1] += " " + line
        else:
            out.append(line)
    return out


def paragraphs(html: bytes) -> list[str]:
    lines = join_page_breaks(item_1a(blocks(html)))
    return [line for line in lines if len(line.split()) >= MIN_WORDS]
