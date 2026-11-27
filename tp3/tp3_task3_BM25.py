import os
from collections import Counter
import nltk
import numpy as np
from nltk.stem import PorterStemmer
from nltk.tokenize import RegexpTokenizer
from nltk.corpus import stopwords

# ===== File paths =====

Documents = r"C:\Users\Samy\Desktop\TP-RI\tp1\Collection"  
Output = r"C:\Users\Samy\Desktop\TP-RI\tp1\output"

# ===== BM25 parameters =====

K1 = 1.5
B = 0.75

# ===== Preprocessing =====

Stemmer = PorterStemmer()

try:
    StopWords = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords")
    StopWords = set(stopwords.words("english"))

Pattern = r"(?:[A-Za-z]\.)+|[A-Za-z]+[\-@]\d+(?:\.\d+)?|\d+(?:[\.\,\-]\d+)*%?|/[A-Za-z]+|[A-Za-z]+"
Tokenizer = RegexpTokenizer(Pattern)


def Preprocess(Text):
    """Same pipeline for documents and queries: tokenize, remove stopwords, stem."""
    Tokens = Tokenizer.tokenize(Text.lower())
    Tokens = [Token for Token in Tokens if Token not in StopWords]
    return [Stemmer.stem(Token) for Token in Tokens]


PreprocessQuery = Preprocess

# ===== Queries (relevant docs only used to mark them in the output) =====

Queries = {
    "q1": "large language models for information retrieval and ranking",
    "q2": "LLM for information retrieval and Ranking",
    "q3": "query Reformulation in information retrieval",
    "q4": "ranking Documents",
    "q5": "Optimizing recommendation systems with LLMs by leveraging item metadata",
}

Relevant = {
    "q1": ["D2", "D4"],
    "q2": ["D2", "D4"],
    "q3": ["D4", "D1"],
    "q4": ["D2", "D1"],
    "q5": ["D3", "D6"],
}


# ===== Load documents =====

def LoadDocuments(Folder):
    """Returns {doc_id: text}. doc_id = file name without extension (D1.txt -> D1)."""
    Docs = {}
    for Name in sorted(os.listdir(Folder)):
        if Name.endswith(".txt"):
            with open(os.path.join(Folder, Name), encoding="utf-8", errors="ignore") as F:
                Docs[os.path.splitext(Name)[0]] = F.read()
    return Docs


# ===== Statistics needed by BM25 =====

def BuildStatistics(Docs):
    """TF[i, j] = tf of term i in doc j ; dl[j] = length of doc j ; n[i] = docs containing term i."""
    DocIds = list(Docs.keys())
    DocTokens = [Preprocess(Docs[Id]) for Id in DocIds]
    DocCounts = [Counter(Tokens) for Tokens in DocTokens]

    Vocab = sorted(set().union(*DocCounts))
    TermIndex = {Term: i for i, Term in enumerate(Vocab)}

    TF = np.zeros((len(Vocab), len(DocIds)), dtype=np.float64)
    for j, Counts in enumerate(DocCounts):
        for Term, Count in Counts.items():
            TF[TermIndex[Term], j] = Count

    dl = np.array([len(Tokens) for Tokens in DocTokens], dtype=np.float64)   # document lengths
    n = (TF > 0).sum(axis=1)                                                  # n_i
    return TF, dl, n, TermIndex, DocIds


# ===== BM25 =====
# RSV(q,d) = sum_{i in q}  log((N - n_i + 0.5) / (n_i + 0.5))
#                          * ((k1 + 1) * tf_i) / (k1 * ((1 - b) + b * dl/avdl) + tf_i)

def Rank(Query, TF, dl, n, TermIndex, DocIds):
    N = TF.shape[1]
    avdl = dl.mean()

    Terms = set(PreprocessQuery(Query)) & set(TermIndex)
    if not Terms:
        return [(Id, 0.0) for Id in DocIds]

    Rows = [TermIndex[T] for T in Terms]

    Idf = np.log((N - n[Rows] + 0.5) / (n[Rows] + 0.5))                      # one value per query term
    Tf = TF[Rows, :]                                                          # terms x docs
    Norm = K1 * ((1 - B) + B * dl / avdl)                                     # one value per doc
    TfPart = ((K1 + 1) * Tf) / (Norm[None, :] + Tf)                           # terms x docs

    Scores = Idf @ TfPart
    Order = np.argsort(-Scores, kind="stable")
    return [(DocIds[j], float(Scores[j])) for j in Order]


# ===== Run =====

Docs = LoadDocuments(Documents)
TF, dl, n, TermIndex, DocIds = BuildStatistics(Docs)

print(f"{len(DocIds)} documents, {len(TermIndex)} terms, avdl = {dl.mean():.1f}, k1 = {K1}, b = {B}")

os.makedirs(Output, exist_ok=True)
with open(os.path.join(Output, "bm25_ranking.txt"), "w", encoding="utf-8") as F:
    for QueryId, Text in Queries.items():
        Ranking = Rank(Text, TF, dl, n, TermIndex, DocIds)
        print(f"\n{QueryId}: {Text}   (relevant: {', '.join(Relevant[QueryId])})")
        for Position, (DocId, Score) in enumerate(Ranking, start=1):
            F.write(f"{QueryId}\t{Position}\t{DocId}\t{Score:.6f}\n")
            Mark = "*" if DocId in Relevant[QueryId] else " "
            print(f"{Position:>4} {Mark} {DocId:<10} {Score:.4f}")