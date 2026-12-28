"""A small SEC EDGAR client: identified, rate limited and cached on disk.

EDGAR asks every automated reader to say who it is (User-Agent with a name and
an email address) and to stay under ten requests per second. The address is read
from the SEC_USER_AGENT environment variable, so it never ends up in the code.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import requests

DATA = Path(__file__).resolve().parents[1] / "data"
MIN_INTERVAL = 0.2  # seconds between requests: five a second, half the SEC's limit
_last_request = 0.0


def user_agent() -> str:
    value = os.environ.get("SEC_USER_AGENT", "").strip()
    if "@" not in value:
        raise SystemExit(
            "Set SEC_USER_AGENT to your name and email first, for example:\n"
            '  export SEC_USER_AGENT="Jane Doe jane@example.com"'
        )
    return value


def fetch(url: str, *, refresh: bool = False) -> bytes:
    """Return the body of `url`, from data/cache when it has been read before."""
    global _last_request
    cached = DATA / "cache" / re.sub(r"[^A-Za-z0-9._-]+", "_", url.split("://", 1)[1])
    if cached.exists() and not refresh:
        return cached.read_bytes()
    headers = {"User-Agent": user_agent(), "Accept-Encoding": "gzip, deflate"}
    for attempt in range(5):
        time.sleep(max(0.0, MIN_INTERVAL - (time.monotonic() - _last_request)))
        response = requests.get(url, headers=headers, timeout=60)
        _last_request = time.monotonic()
        if response.status_code == 200:
            break
        # 403 and 429 are how EDGAR says "slow down"; 5xx is a passing fault.
        if response.status_code not in (403, 429, 500, 502, 503, 504):
            break
        time.sleep(5 * (attempt + 1))
    response.raise_for_status()
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(response.content)
    return response.content


def company_facts(cik: int) -> dict:
    return json.loads(fetch(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"))


def filings(cik: int, form: str) -> list[dict]:
    """Every filing of exactly this form, oldest first."""
    base = "https://data.sec.gov/submissions/"
    main = json.loads(fetch(f"{base}CIK{cik:010d}.json"))
    pages = [main["filings"]["recent"]]
    pages += [json.loads(fetch(base + f["name"])) for f in main["filings"]["files"]]
    found = []
    for page in pages:
        for i, kind in enumerate(page["form"]):
            if kind != form:
                continue
            accession = page["accessionNumber"][i]
            document = page["primaryDocument"][i]
            found.append({
                "accession": accession,
                "filed": page["filingDate"][i],
                "period": page["reportDate"][i],
                "items": page["items"][i],
                "url": f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}/{document}",
            })
    return sorted(found, key=lambda f: f["filed"])
