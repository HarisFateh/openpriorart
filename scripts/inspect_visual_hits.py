"""Join visual result publications with local EP text and bibliographic metadata."""
import argparse
import json
from pathlib import Path
import pandas as pd

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--publication",action="append",required=True)
    a = p.parse_args()
    patents = pd.read_parquet(a.data/"patents.parquet")
    texts = pd.read_parquet(a.data/"texts.parquet",columns=["publication_id","language","title","abstract"])
    results = []
    for pid in a.publication:
        b = patents[patents.publication_id == pid]
        t = texts[(texts.publication_id == pid) & (texts.language == "en")]
        if len(b) != 1:
            raise ValueError(f"Expected one publication row for {pid}, got {len(b)}")
        fields = [k for k in ("publication_id","application_number","publication_date","kind","ipc","cpc","priorities_json") if k in b.columns]
        meta = json.loads(b[fields].to_json(orient="records"))[0]
        meta["english_text"] = json.loads(t[["title","abstract"]].to_json(orient="records"))
        results.append(meta)
    print(json.dumps({"publications":results,"note":"Shared classifications or priorities are clues, not verified family identity or relevance."},indent=2,ensure_ascii=False))

if __name__=="__main__":
    main()
