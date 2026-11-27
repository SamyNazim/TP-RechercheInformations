import os
import math
import nltk
import numpy as np
from nltk.stem import PorterStemmer
from nltk.tokenize import RegexpTokenizer
from nltk.corpus import stopwords

# ===== File paths =====

Documents = r"C:\Users\Samy\Desktop\TP-RI\tp1\Collection"   
Output = r"C:\Users\Samy\Desktop\TP-RI\tp1\output"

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


PreprocessQuery = Preprocess  # keep your original name


# ===== Step 1: load documents =====

def LoadDocuments(Folder):
    """Returns {doc_id: text}. Here: one .txt file per document (adapt if needed)."""
    Docs = {}
    for Name in sorted(os.listdir(Folder)):
        if Name.endswith(".txt"):
            with open(os.path.join(Folder, Name), encoding="utf-8", errors="ignore") as F:
                Docs[Name] = F.read()
    return Docs


# ===== Step 2: binary term-document matrix =====

def BuildBinaryMatrix(Docs):
    """Matrix[i, j] = 1 if term i appears in document j, else 0."""
    DocIds = list(Docs.keys())
    DocTerms = [set(Preprocess(Docs[Id])) for Id in DocIds]   # set -> presence only

    Vocab = sorted(set().union(*DocTerms))
    TermIndex = {Term: i for i, Term in enumerate(Vocab)}

    Matrix = np.zeros((len(Vocab), len(DocIds)), dtype=np.int8)
    for j, Terms in enumerate(DocTerms):
        for Term in Terms:
            Matrix[TermIndex[Term], j] = 1

    return Matrix, TermIndex, DocIds


# ===== Step 3: classic BIR weights (no learning data, smoothed) =====
# w_i = log( (N - n_i + 0.5) / (n_i + 0.5) )

def ComputeWeights(Matrix):
    N = Matrix.shape[1]                 # number of documents
    n = Matrix.sum(axis=1)              # n_i = number of documents containing term i
    return np.log((N - n + 0.5) / (n + 0.5))


# ===== Step 4: RSV and ranking =====
# RSV(q, d) = sum of w_i over the query terms present in d

def Rank(Query, Matrix, Weights, TermIndex, DocIds):
    QueryTerms = set(PreprocessQuery(Query))                       # each term counted once
    Rows = [TermIndex[T] for T in QueryTerms if T in TermIndex]    # ignore unknown terms

    if not Rows:
        return [(Id, 0.0) for Id in DocIds]

    # (weights of query terms) x (binary rows of query terms) -> one score per document
    Scores = Weights[Rows] @ Matrix[Rows, :]

    Order = np.argsort(-Scores, kind="stable")                     # best first, ties keep doc order
    return [(DocIds[j], float(Scores[j])) for j in Order]


# ===== Queries =====

Queries = {
    "q1": "large language models for information retrieval and ranking",
    "q2": "LLM for information retrieval and Ranking",
    "q3": "query Reformulation in information retrieval",
    "q4": "ranking Documents",
    "q5": "Optimizing recommendation systems with LLMs by leveraging item metadata",
}


# ===== Rank every query =====

def RankAllQueries(Queries, Matrix, Weights, TermIndex, DocIds):
    """Returns {query_id: [(doc_id, score), ...]} with each ranking sorted best first."""
    return {
        QueryId: Rank(Text, Matrix, Weights, TermIndex, DocIds)
        for QueryId, Text in Queries.items()
    }


# ===== Run =====

Docs = LoadDocuments(Documents)
Matrix, TermIndex, DocIds = BuildBinaryMatrix(Docs)
Weights = ComputeWeights(Matrix)

print(f"{len(DocIds)} documents, {len(TermIndex)} terms")

Rankings = RankAllQueries(Queries, Matrix, Weights, TermIndex, DocIds)

os.makedirs(Output, exist_ok=True)
with open(os.path.join(Output, "bir_ranking.txt"), "w", encoding="utf-8") as F:
    for QueryId, Ranking in Rankings.items():
        print(f"\n{QueryId}: {Queries[QueryId]}")
        for Position, (DocId, Score) in enumerate(Ranking, start=1):
            F.write(f"{QueryId}\t{Position}\t{DocId}\t{Score:.6f}\n")
            print(f"{Position:>4}  {DocId:<20} {Score:.4f}")