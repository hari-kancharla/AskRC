"""Literature scan agent.

Queries the arXiv API with a set of targeted queries (each query is
independent; results are deduplicated) and prints a compact bibliography:
id, title, published, summary (first 400 chars).

Usage:
    python research/tools/literature_scan.py 'q1' 'q2' ...
"""

from __future__ import annotations

import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

NS = {"atom": "http://www.w3.org/2005/Atom"}


def _fetch(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.read()


def query(query_str, max_results=15):
    base = "http://export.arxiv.org/api/query"
    params = urllib.parse.urlencode(
        {"search_query": query_str, "start": 0, "max_results": max_results})
    xml = _fetch(base + "?" + params)
    root = ET.fromstring(xml)
    out = []
    for e in root.findall("atom:entry", NS):
        title = " ".join(e.findtext("atom:title", default="", namespaces=NS).split())
        summary = " ".join(e.findtext("atom:summary", default="", namespaces=NS).split())
        pub = e.findtext("atom:published", default="", namespaces=NS)
        aid = e.findtext("atom:id", default="", namespaces=NS)
        out.append({"id": aid, "title": title, "summary": summary[:400],
                    "published": pub})
    return out


def main():
    queries = sys.argv[1:]
    seen = set()
    for q in queries:
        try:
            res = query(q, max_results=15)
        except Exception as ex:
            print("QUERY ERROR", q, ex)
            continue
        for r in res:
            if r["id"] in seen:
                continue
            seen.add(r["id"])
            print("### " + r["id"])
            print("TITLE: " + r["title"])
            print("DATE: " + r["published"])
            print("SUM: " + r["summary"])
            print()


if __name__ == "__main__":
    main()
