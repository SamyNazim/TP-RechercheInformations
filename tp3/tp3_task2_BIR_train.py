import os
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


PreprocessQuery = Preprocess

# ===== Queries and learning data =====

Queries = {
    "q1": "large language models for information retrieval and ranking",
    "q2": "LLM for information retrieval and Ranking",
    "q3": "query Reformulation in information retrieval",
    "q4": "ranking Documents",
    "q5": "Optimizing recommendation systems with LLMs by leveraging item metadata",
}

# Known relevant documents per query (the learning data)
Relevant = {
    "q1": ["D2", "D4"],
    "q2": ["D2", "D4"],
    "q3": ["D4", "D1"],
    "q4": ["D2", "D1"],
    "q5": ["D3", "D6"],
}


# ===== Load documents + binary matrix =====

def LoadDocuments(Folder):
    """Returns {doc_id: text}. doc_id = file name without extension (D1.txt -> D1)."""
    Docs = {}
    for Name in sorted(os.listdir(Folder)):
        if Name.endswith(".txt"):
            with open(os.path.join(Folder, Name), encoding="utf-8", errors="ignore") as F:
                Docs[os.path.splitext(Name)[0]] = F.read()
    return Docs


def BuildBinaryMatrix(Docs):
    """Matrix[i, j] = 1 if term i appears in document j, else 0."""
    DocIds = list(Docs.keys())
    DocTerms = [set(Preprocess(Docs[Id])) for Id in DocIds]

    Vocab = sorted(set().union(*DocTerms))
    TermIndex = {Term: i for i, Term in enumerate(Vocab)}

    Matrix = np.zeros((len(Vocab), len(DocIds)), dtype=np.int8)
    for j, Terms in enumerate(DocTerms):
        for Term in Terms:
            Matrix[TermIndex[Term], j] = 1

    return Matrix, TermIndex, DocIds


# ===== BIR weights WITH learning data (smoothed) =====
# w_i = log( (r_i + 0.5) / (R - r_i + 0.5)  /  (n_i - r_i + 0.5) / (N - n_i - R + r_i + 0.5) )
#   N   = number of documents
#   R   = number of relevant documents for the query
#   n_i = number of documents containing term i
#   r_i = number of relevant documents containing term i

def ComputeWeights(Matrix, RelevantColumns):
    N = Matrix.shape[1]
    R = len(RelevantColumns)
    n = Matrix.sum(axis=1)
    r = Matrix[:, RelevantColumns].sum(axis=1)

    Numerator = (r + 0.5) / (R - r + 0.5)
    Denominator = (n - r + 0.5) / (N - n - R + r + 0.5)
    return np.log(Numerator / Denominator)


# ===== RSV and ranking =====

def Rank(Query, RelevantIds, Matrix, TermIndex, DocIds):
    RelevantColumns = [DocIds.index(Id) for Id in RelevantIds]
    Weights = ComputeWeights(Matrix, RelevantColumns)

    QueryTerms = set(PreprocessQuery(Query))
    Rows = [TermIndex[T] for T in QueryTerms if T in TermIndex]

    if not Rows:
        return [(Id, 0.0) for Id in DocIds]

    Scores = Weights[Rows] @ Matrix[Rows, :]
    Order = np.argsort(-Scores, kind="stable")
    return [(DocIds[j], float(Scores[j])) for j in Order]


def RankAllQueries(Queries, Relevant, Matrix, TermIndex, DocIds):
    return {
        QueryId: Rank(Text, Relevant[QueryId], Matrix, TermIndex, DocIds)
        for QueryId, Text in Queries.items()
    }


# ===== Run =====

Docs = LoadDocuments(Documents)
Matrix, TermIndex, DocIds = BuildBinaryMatrix(Docs)

print(f"{len(DocIds)} documents, {len(TermIndex)} terms")

Rankings = RankAllQueries(Queries, Relevant, Matrix, TermIndex, DocIds)

os.makedirs(Output, exist_ok=True)
with open(os.path.join(Output, "bir_learning_ranking.txt"), "w", encoding="utf-8") as F:
    for QueryId, Ranking in Rankings.items():
        print(f"\n{QueryId}: {Queries[QueryId]}   (relevant: {', '.join(Relevant[QueryId])})")
        Positions = {}
        for Position, (DocId, Score) in enumerate(Ranking, start=1):
            F.write(f"{QueryId}\t{Position}\t{DocId}\t{Score:.6f}\n")
            Positions[DocId] = Position
            Mark = "*" if DocId in Relevant[QueryId] else " "
            print(f"{Position:>4} {Mark} {DocId:<10} {Score:.4f}")
        print("Ranks of relevant docs:", {Id: Positions[Id] for Id in Relevant[QueryId]})