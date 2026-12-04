from Bio import Entrez
import requests
import os
import time


class PubMedFetcher:
    """
    Fetches medical research papers from PubMed.
    Downloads abstracts and full-text PDFs where available.
    """

    def __init__(self, email="hatim.omari.pro@gmail.com"):
        Entrez.email = email

    def search(self, query, max_results=10):
        """Search PubMed and return list of PMIDs."""
        print(f"🔍 Searching PubMed: '{query}'")
        handle = Entrez.esearch(
            db="pubmed",
            term=query,
            retmax=max_results,
            sort="relevance"
        )
        record = Entrez.read(handle)
        handle.close()

        pmids = record["IdList"]
        print(f"✅ Found {len(pmids)} papers")
        return pmids

    def fetch_abstracts(self, pmids):
        """Fetch paper abstracts and metadata for a list of PMIDs."""
        if not pmids:
            return []

        handle = Entrez.efetch(
            db="pubmed",
            id=",".join(pmids),
            rettype="xml",
            retmode="xml"
        )
        records = Entrez.read(handle)
        handle.close()

        papers = []
        for article in records["PubmedArticle"]:
            try:
                medline = article["MedlineCitation"]
                article_data = medline["Article"]

                title = str(article_data.get("ArticleTitle", "Unknown Title"))

                abstract = ""
                if "Abstract" in article_data:
                    abstract_texts = article_data["Abstract"].get("AbstractText", [])
                    if isinstance(abstract_texts, list):
                        abstract = " ".join([str(t) for t in abstract_texts])
                    else:
                        abstract = str(abstract_texts)

                authors = []
                if "AuthorList" in article_data:
                    for author in article_data["AuthorList"]:
                        if "LastName" in author:
                            name = author["LastName"]
                            if "ForeName" in author:
                                name += f", {author['ForeName']}"
                            authors.append(name)

                pmid = str(medline["PMID"])

                journal = ""
                if "Journal" in article_data:
                    journal = str(
                        article_data["Journal"].get("Title", "")
                    )

                papers.append({
                    "pmid": pmid,
                    "title": title,
                    "abstract": abstract,
                    "authors": authors,
                    "journal": journal,
                    "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                    "source": f"PubMed_{pmid}"
                })

                time.sleep(0.3)

            except Exception as e:
                print(f"⚠️ Error parsing article: {e}")
                continue

        return papers

    def search_and_fetch(self, query, max_results=10):
        """Search PubMed and return full paper data."""
        pmids = self.search(query, max_results)
        if not pmids:
            return []
        papers = self.fetch_abstracts(pmids)
        return papers