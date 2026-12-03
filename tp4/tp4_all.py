import os
import math
import numpy as np
import nltk
from nltk.stem import PorterStemmer
from nltk.tokenize import RegexpTokenizer
from nltk.corpus import stopwords

OutputFolder = r"C:\Users\Samy\Desktop\TP-RI\tp1\output"
WeightedFile = os.path.join(OutputFolder, "DocTerm_Regex_Porter_weighted.txt")

# ===== Step 1 + 2: read tf(w,d)  (line format: Doc Term tf weight) =====
Tf = {}        # Tf[doc][term] = tf(w,d)
with open(WeightedFile, encoding="utf-8") as File:
    for Line in File:
        Parts = Line.split()
        if len(Parts) >= 3:
            Tf.setdefault(Parts[0], {})[Parts[1]] = int(Parts[2])

DocLength = {Doc: sum(Tf[Doc].values()) for Doc in Tf}      # |d|

# ===== Step 3: cf(w,C), |C|, V(C) =====
Cf = {}
for Doc in Tf:
    for Term in Tf[Doc]:
        Cf[Term] = Cf.get(Term, 0) + Tf[Doc][Term]
CollectionLength = sum(DocLength.values())                   # |C| (tokens)
VocabCollection = set(Cf)                                    # V(C)

# ===== Query preprocessing (Regex + Porter) =====
nltk.download("stopwords", quiet=True)
StopWords = set(stopwords.words("english"))
Stemmer = PorterStemmer()
Pattern = r"(?:[A-Za-z]\.)+|[A-Za-z]+[\-@]\d+(?:\.\d+)?|\d+(?:[\.\,\-]\d+)*%?|/[A-Za-z]+|[A-Za-z]+"
Tokenizer = RegexpTokenizer(Pattern)

def Preprocess(Text):
    Tokens = Tokenizer.tokenize(Text.lower())
    return [Stemmer.stem(T) for T in Tokens if T not in StopWords]

# ===== Step 4 (MLE): P(w|d) = tf(w,d) / |d| =====
def MLE(Term, Doc):
    return Tf[Doc].get(Term, 0) / DocLength[Doc]

# ===== Step 4 (Add-1 / Laplace): P(w|d) = (tf(w,d) + 1) / (|d| + |V|) =====
def Laplace(Term, Doc):
    return (Tf[Doc].get(Term, 0) + 1) / (DocLength[Doc] + len(VocabCollection))

# ===== Step 4 (Good-Turing, approximated version) =====
# Normal version: r* = (r+1) * N(r+1) / N(r), but N(r+1) is often 0 on a short document
# (about 130 words), which would give r* = 0. So N(r) is smoothed with a line
# log N(r) = a + b log r fitted on the document, and r* = (r+1) * S(r+1) / S(r).
# Seen word:   P(w|d) = r* / |d|
# Unseen word: P(w|d) = N(1) / ( |d| * N(0) ),  N(0) = |V(C)| - |V(d)|
RStar = {}      # RStar[doc][r] = r*
Unseen = {}     # Unseen[doc]   = probability of one unseen word
for Doc in Tf:
    Nr = {}
    for Count in Tf[Doc].values():
        Nr[Count] = Nr.get(Count, 0) + 1                      # N(r)
    Rs = sorted(Nr)
    b, a = np.polyfit(np.log(Rs), np.log([Nr[r] for r in Rs]), 1)
    S = lambda r: math.exp(a + b * math.log(r))
    RStar[Doc] = {r: (r + 1) * S(r + 1) / S(r) for r in Rs}
    N0 = len(VocabCollection) - len(Tf[Doc])
    Unseen[Doc] = Nr[1] / (DocLength[Doc] * N0)

def GoodTuring(Term, Doc):
    Count = Tf[Doc].get(Term, 0)
    if Count == 0:
        return Unseen[Doc]
    return RStar[Doc][Count] / DocLength[Doc]

# ===== Step 4 (Jelinek-Mercer, lambda = 0.4) =====
# P(w|d) = lambda * P(w|d) + (1 - lambda) * P(w|C),   P(w|C) = cf(w,C) / |C|
Lambda = 0.4

def JelinekMercer(Term, Doc):
    if Term not in VocabCollection:
        return 1.0        # word absent from the whole collection: ignore it
    return Lambda * Tf[Doc].get(Term, 0) / DocLength[Doc] + (1 - Lambda) * Cf.get(Term, 0) / CollectionLength

# ===== Step 4 (Dirichlet, mu = 0.3 * Navg) =====
# Navg = (1/|C|) * sum of N_d  (|C| = number of documents here), mu = 0.3 * Navg
# P(w|d) = (tf(w,d) + mu * P(w|C)) / (|d| + mu)
Navg = sum(DocLength.values()) / len(DocLength)
Mu = 0.3 * Navg

def Dirichlet(Term, Doc):
    if Term not in VocabCollection:
        return 1.0        # word absent from the whole collection: ignore it
    return (Tf[Doc].get(Term, 0) + Mu * Cf.get(Term, 0) / CollectionLength) / (DocLength[Doc] + Mu)

# ===== Step 5: ranking =====
def Score(Model, Query, Doc):
    Result = 1.0
    for Term in Query:
        Result *= Model(Term, Doc)
    return Result

Queries = {
    "q1": "large language models for information retrieval and ranking",
    "q2": "LLM for information retrieval and Ranking",
    "q3": "query Reformulation in information retrieval",
    "q4": "ranking Documents",
    "q5": "Optimizing recommendation systems with LLMs by leveraging item metadata",
}

def RunModel(ModelName, Model):
    print(f"\n==================== {ModelName} ====================")
    for Name, Text in Queries.items():
        Query = Preprocess(Text)
        Scores = {Doc: Score(Model, Query, Doc) for Doc in Tf}
        Ranking = sorted(Scores.items(), key=lambda x: x[1], reverse=True)
        print(f"\n{Name}: {Text}")
        for Position, (Doc, Value) in enumerate(Ranking, start=1):
            print(f"  {Position}. {Doc}  P(q|d) = {Value:.4e}")

print(f"Navg = {Navg:.2f}, mu = {Mu:.2f}")
RunModel("MLE", MLE)
RunModel("Add-1 (Laplace)", Laplace)
RunModel("Good-Turing (approximated)", GoodTuring)
RunModel(f"Jelinek-Mercer (lambda = {Lambda})", JelinekMercer)
RunModel(f"Dirichlet (mu = {Mu:.2f})", Dirichlet)