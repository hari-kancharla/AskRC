"""arXiv query helper used by the LiteratureAgent.

Queries the arXiv API (http://export.arxiv.org/api/query) with a list of
search terms and prints a compact bibliography (id, title, abstract,
published date). Used to populate research/literature/reading_log.md.
"""

from __future__ import annotations

import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET


def query_arxiv(terms, max_results=20):
    base = "http://export.arxiv.org/api/query"
    params = urllib.parse.urlencode(
        {"search_query": "all:" + " AND ".join('"%s"' % t for t in terms),
         "start": 0, "max_results": max_results})
    url = base + "?" + params
    with urllib.request.urlopen(url, timeout=30) as r:
        xml = r.read()
    root = ET.fromstring(xml)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    entries = []
    for e in root.findall("atom:entry", ns):
        title = " ".join(e.findtext("atom:title", default="", namespaces=ns).split())
        summary = " ".join(e.findtext("atom:summary", default="", namespaces=ns).split())
        pub = e.findtext("atom:published", default="", namespaces=ns)
        aid = e.findtext("atom:id", default="", namespaces=ns)
        entries.append({"id": aid, "title": title, "summary": summary,
                        "published": pub})
    return entries


def main():
    terms = sys.argv[1:]
    if not terms:
        print("usage: arxiv_query.py 'term1' 'term2' ...")
        return
    for e in query_arxiv(terms, max_results=30):
        print("=" * 80)
        print(e["id"])
        print(e["title"])
        print(e["published"])
        print(e["summary"][:600])


if __name__ == "__main__":
    main()
