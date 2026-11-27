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


# ===== Term-frequency matrix (instead of a binary one) =====

def BuildTFMatrix(Docs):
    """TF[i, j] = number of occurrences of term i in document j."""
    DocIds = list(Docs.keys())
    DocCounts = [Counter(Preprocess(Docs[Id])) for Id in DocIds]

    Vocab = sorted(set().union(*DocCounts))
    TermIndex = {Term: i for i, Term in enumerate(Vocab)}

    TF = np.zeros((len(Vocab), len(DocIds)), dtype=np.float64)
    for j, Counts in enumerate(DocCounts):
        for Term, Count in Counts.items():
            TF[TermIndex[Term], j] = Count

    return TF, TermIndex, DocIds


def ComputeDocWeights(TF, Binary):
    """w_ij = TF-IDF = (tf_ij / max tf in doc j) * log10(N / n_i)."""
    N = TF.shape[1]
    n = np.maximum(Binary.sum(axis=1), 1)              # n_i (avoid division by zero)
    Tf = TF / np.maximum(TF.max(axis=0), 1)            # normalised TF
    Idf = np.log10(N / n)
    return Tf * Idf[:, None]


# ===== Probabilistic weights (the log part of BIR) =====

def WeightsWithoutLearning(Binary):
    # log( (N - n_i + 0.5) / (n_i + 0.5) )
    N = Binary.shape[1]
    n = Binary.sum(axis=1)
    return np.log((N - n + 0.5) / (n + 0.5))


def WeightsWithLearning(Binary, RelevantColumns):
    # log( ((r+0.5)/(R-r+0.5)) / ((n-r+0.5)/(N-n-R+r+0.5)) )
    N = Binary.shape[1]
    R = len(RelevantColumns)
    n = Binary.sum(axis=1)
    r = Binary[:, RelevantColumns].sum(axis=1)
    return np.log(((r + 0.5) / (R - r + 0.5)) / ((n - r + 0.5) / (N - n - R + r + 0.5)))


# ===== Extended BIR: RSV(q, d_j) = sum_i  w_ij * qtf_i * logweight_i =====
# w_ij = TF-IDF of term i in document j, qtf_i = 1 if term i is in the query (binary query)

def Rank(Query, LogWeights, W, TermIndex, DocIds):
    Terms = set(PreprocessQuery(Query)) & set(TermIndex)           # binary query vector: 1 if term in query

    if not Terms:
        return [(Id, 0.0) for Id in DocIds]

    Rows = [TermIndex[T] for T in Terms]

    Scores = LogWeights[Rows] @ W[Rows, :]                         # qtf_i = 1 for every query term
    Order = np.argsort(-Scores, kind="stable")
    return [(DocIds[j], float(Scores[j])) for j in Order]


def RankAllQueries(Queries, W, Binary, TermIndex, DocIds, UseLearning):
    Rankings = {}
    NoLearning = WeightsWithoutLearning(Binary)
    for QueryId, Text in Queries.items():
        if UseLearning:
            Columns = [DocIds.index(Id) for Id in Relevant[QueryId]]
            LogWeights = WeightsWithLearning(Binary, Columns)
        else:
            LogWeights = NoLearning
        Rankings[QueryId] = Rank(Text, LogWeights, W, TermIndex, DocIds)
    return Rankings


def Report(Rankings, FileName, Title):
    print(f"\n=========== {Title} ===========")
    with open(os.path.join(Output, FileName), "w", encoding="utf-8") as F:
        for QueryId, Ranking in Rankings.items():
            print(f"\n{QueryId}: {Queries[QueryId]}   (relevant: {', '.join(Relevant[QueryId])})")
            for Position, (DocId, Score) in enumerate(Ranking, start=1):
                F.write(f"{QueryId}\t{Position}\t{DocId}\t{Score:.6f}\n")
                Mark = "*" if DocId in Relevant[QueryId] else " "
                print(f"{Position:>4} {Mark} {DocId:<10} {Score:.4f}")


# ===== Run =====

Docs = LoadDocuments(Documents)
TF, TermIndex, DocIds = BuildTFMatrix(Docs)
Binary = (TF > 0).astype(np.int8)          # presence/absence, needed for n_i and r_i
W = ComputeDocWeights(TF, Binary)

print(f"{len(DocIds)} documents, {len(TermIndex)} terms")

os.makedirs(Output, exist_ok=True)

Report(RankAllQueries(Queries, W, Binary, TermIndex, DocIds, UseLearning=False),
       "bir_extended_no_learning.txt", "Extended BIR - WITHOUT learning data")

Report(RankAllQueries(Queries, W, Binary, TermIndex, DocIds, UseLearning=True),
       "bir_extended_learning.txt", "Extended BIR - WITH learning data")