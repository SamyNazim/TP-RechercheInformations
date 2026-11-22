import os
import nltk
import numpy as np
from nltk.stem import PorterStemmer
from nltk.tokenize import RegexpTokenizer
from nltk.corpus import stopwords

# ===== File paths =====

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

def PreprocessQuery(Query):

    Tokens = Tokenizer.tokenize(Query.lower())

    Tokens = [
        Token for Token in Tokens
        if Token not in StopWords
    ]

    Tokens = [
        Stemmer.stem(Token)
        for Token in Tokens
    ]

    return Tokens

# ===== Step 1: Build the TF-IDF matrix W (terms x documents) =====

DocTermFile = os.path.join(Output, "DocTerm_Regex_Porter_weighted.txt")

Entries = []
with open(DocTermFile, "r", encoding="utf-8") as File:
    for Line in File:
        Doc, Term, Freq, Weight = Line.split()
        Entries.append((Doc, Term, float(Weight)))

Terms = sorted({T for _, T, _ in Entries})
Docs = sorted({D for D, _, _ in Entries}, key=lambda d: int(d[1:]))

TermIndex = {T: i for i, T in enumerate(Terms)}
DocIndex = {D: j for j, D in enumerate(Docs)}

W = np.zeros((len(Terms), len(Docs)))
for Doc, Term, Weight in Entries:
    W[TermIndex[Term], DocIndex[Doc]] = Weight

# ===== Step 2: SVD of W =====

U, S, VT = np.linalg.svd(W, full_matrices=False)


# ===== Step 3: Truncate to k = 3 =====

k = 3

Uk = U[:, :k]          # (391, 3)  terms x concepts
Sk = np.diag(S[:k])    # (3, 3)    top-k singular values
VTk = VT[:k, :]        # (3, 6)    concepts x documents

# ===== Step 4: Binary query vectors =====

Queries = {
    "q1": "large language models for information retrieval and ranking",
    "q2": "LLM for information retrieval and Ranking",
    "q3": "query Reformulation in information retrieval",
    "q4": "ranking Documents",
    "q5": "Optimizing recommendation systems with LLMs by leveraging item metadata",
}

QueryVectors = {}
for Name, Text in Queries.items():
    Tokens = PreprocessQuery(Text)
    q = np.zeros(len(Terms))
    for Token in Tokens:
        if Token in TermIndex:
            q[TermIndex[Token]] = 1      # 1 if the term exists, 0 otherwise
    QueryVectors[Name] = q

# ===== Step 5: Project the queries into the latent space (k = 3) =====

Sk_inv = np.linalg.inv(Sk)          # Σk^-1  (3 x 3)

QueryLatent = {}
for Name, q in QueryVectors.items():
    QueryLatent[Name] = Sk_inv @ Uk.T @ q     # q_k = Σk^-1 · Ukᵀ · q  -> shape (3,)

# Documents in the same space: one row per document (6 x 3)
DocLatent = VTk.T

# ===== Step 6: Cosine similarity and ranking =====

def Cosine(a, b):
    Norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / Norm) if Norm > 0 else 0.0

Rankings = {}
for Name, qk in QueryLatent.items():
    Sims = [Cosine(qk, DocLatent[j]) for j in range(len(Docs))]
    Order = np.argsort(Sims)[::-1]          # decreasing similarity
    Rankings[Name] = [(Docs[j], Sims[j]) for j in Order]

    print(f"\n{Name}: {Queries[Name]}")
    for Rank, (Doc, Sim) in enumerate(Rankings[Name], start=1):
        print(f"  {Rank}. {Doc}  cos = {Sim:.4f}")
        