"""Search OpenAlex for flood papers since 2016, keep the relevant ones, and save title, year, link and abstract."""
import re
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import requests

SEARCHES = {
    "prediction": ["street-scale urban flood prediction machine learning", "urban pluvial flood nowcasting radar",
                   "deep learning urban flood depth forecasting sensors", "neural network urban inundation surrogate model",
                   "road flooding prediction traffic", "graph neural network urban flood", "transformer urban flood forecasting",
                   "flash flood warning lead time urban"],
    "causes": ["urban pluvial flooding causes drainage capacity", "storm drain inlet clogging urban flooding",
               "impervious surface urban flooding", "catch basin blockage leaves sediment flooding",
               "short duration rainfall intensity urban flooding", "sewer capacity street flooding topography"],
    "data": ["311 flood reports bias underreporting", "crowdsourced urban flood data validation",
             "low-cost flood sensor street", "traffic camera flood detection", "Waze flood reports",
             "urban flood model validation observed data"],
    "use": ["real-time flood map emergency response evaluation", "flood warning false alarms trust",
            "flooded roads vehicles stability depth", "flash flood vehicle deaths", "urban flooding traffic disruption",
            "flood sensor city operations decision making"],
    "disagree": ["limitations machine learning flood prediction transferability", "spatial cross-validation overestimates accuracy",
                 "uncertainty urban flood forecasting rainfall", "simple baseline deep learning hydrology comparison"],
}
MUST = re.compile(r"flood|inundat|waterlog|inlet|catch basin|cross-validation", re.I)
CITY = re.compile(r"urban|city|cities|street|road|vehicle|sewer|drain|inlet|cross-validation", re.I)
SKIP = re.compile(r"river basin|river flood|glacier|dam break|tsunami|crop|landslide|groundwater flood", re.I)


def words(index):
    places = [(spot, word) for word, spots in (index or {}).items() for spot in spots]
    return " ".join(word for _, word in sorted(places))


def search(job):
    theme, text = job
    reply = requests.get("https://api.openalex.org/works", timeout=60, params={
        "search": text, "per-page": 50, "filter": "from_publication_date:2016-01-01,has_abstract:true",
        "select": "id,doi,title,publication_year,cited_by_count,type,abstract_inverted_index"})
    rows = []
    for rank, item in enumerate(reply.json().get("results", [])):
        rows.append({"theme": theme, "rank": rank, "title": item["title"], "year": item["publication_year"], "doi": item["doi"],
                     "cited": item["cited_by_count"], "abstract": words(item["abstract_inverted_index"])})
    return rows


def main():
    jobs = [(theme, text) for theme, texts in SEARCHES.items() for text in texts]
    with ThreadPoolExecutor(4) as pool:
        papers = pd.DataFrame([row for rows in pool.map(search, jobs) for row in rows])
    print(len(jobs), "searches,", len(papers), "results")
    papers = papers.dropna(subset=["title", "doi"]).sort_values("rank").drop_duplicates("doi").drop_duplicates("title")
    print(len(papers), "after removing repeats")
    text = papers["title"] + " " + papers["abstract"]
    keep = text.str.contains(MUST) & text.str.contains(CITY) & ~papers["title"].str.contains(SKIP)
    papers = papers[keep]
    print(len(papers), "kept by the rules:", papers.theme.value_counts().to_dict())
    # Abstracts stay out of the saved list because they belong to the publishers.
    papers.drop(columns=["abstract", "rank"]).to_csv("docs/lit_screened.csv", index=False)


if __name__ == "__main__":
    main()
