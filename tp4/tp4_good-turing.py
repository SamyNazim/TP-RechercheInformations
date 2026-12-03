import os
import math
import numpy as np
import nltk
from nltk.stem import PorterStemmer
from nltk.tokenize import RegexpTokenizer
from nltk.corpus import stopwords

OutputFolder = r"C:\Users\Samy\Desktop\TP-RI\tp1\output"
WeightedFile = os.path.join(OutputFolder, "DocTerm_Regex_Porter_weighted.txt")

# ===== Step 1 + 2: read tf(w,d) =====
# each line: Doc Term Frequency [Weight ...]  -> the 3rd column must be the raw count
Tf = {}        # Tf[doc][term] = tf(w,d)
with open(WeightedFile, encoding="utf-8") as File:
    Lines = File.read().splitlines()

for Line in Lines:
    Parts = Line.split()
    if len(Parts) >= 3:
        try:
            Tf.setdefault(Parts[0], {})[Parts[1]] = float(Parts[2])
        except ValueError:
            pass           # header line

if not Tf or any(V != int(V) for D in Tf for V in Tf[D].values()):
    print("Could not read raw counts. First lines of the file:")
    for Line in Lines[:5]:
        print("  ", repr(Line))
    raise SystemExit

DocLength = {Doc: sum(Tf[Doc].values()) for Doc in Tf}      # |d|

# ===== Step 1 + 3: vocabulary of the collection, cf(w,C) =====
Cf = {}
for Doc in Tf:
    for Term in Tf[Doc]:
        Cf[Term] = Cf.get(Term, 0) + Tf[Doc][Term]          # cf(w,C)
VocabCollection = set(Cf)                                    # V(C)
CollectionLength = sum(DocLength.values())                   # |C|

# ===== Query preprocessing (same Regex + Porter as the index) =====
nltk.download("stopwords", quiet=True)
StopWords = set(stopwords.words("english"))
Stemmer = PorterStemmer()
Pattern = r"(?:[A-Za-z]\.)+|[A-Za-z]+[\-@]\d+(?:\.\d+)?|\d+(?:[\.\,\-]\d+)*%?|/[A-Za-z]+|[A-Za-z]+"
Tokenizer = RegexpTokenizer(Pattern)

def Preprocess(Text):
    Tokens = Tokenizer.tokenize(Text.lower())
    return [Stemmer.stem(T) for T in Tokens if T not in StopWords]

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
        Nr[int(Count)] = Nr.get(int(Count), 0) + 1            # N(r)
    Rs = sorted(Nr)
    b, a = np.polyfit(np.log(Rs), np.log([Nr[r] for r in Rs]), 1)
    S = lambda r: math.exp(a + b * math.log(r))
    RStar[Doc] = {r: (r + 1) * S(r + 1) / S(r) for r in Rs}
    N0 = len(VocabCollection) - len(Tf[Doc])
    Unseen[Doc] = Nr[1] / (DocLength[Doc] * N0)

def Score(Query, Doc):
    Result = 1.0
    for Term in Query:
        Count = int(Tf[Doc].get(Term, 0))
        if Count == 0:
            Result *= Unseen[Doc]
        else:
            Result *= RStar[Doc][Count] / DocLength[Doc]
    return Result

# ===== Step 5: ranking =====
Queries = {
    "q1": "large language models for information retrieval and ranking",
    "q2": "LLM for information retrieval and Ranking",
    "q3": "query Reformulation in information retrieval",
    "q4": "ranking Documents",
    "q5": "Optimizing recommendation systems with LLMs by leveraging item metadata",
}

for Name, Text in Queries.items():
    Query = Preprocess(Text)
    Scores = {Doc: Score(Query, Doc) for Doc in Tf}
    Ranking = sorted(Scores.items(), key=lambda x: x[1], reverse=True)
    print(f"\n{Name}: {Text}")
    for Position, (Doc, Value) in enumerate(Ranking, start=1):
        print(f"  {Position}. {Doc}  P(q|d) = {Value:.4e}")