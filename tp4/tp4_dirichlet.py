import os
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

# ===== Step 4 (Dirichlet, mu = 0.3 * Navg) =====
# Navg = average document length = (1 / number of documents) * sum of N_d
# mu = 0.3 * Navg
# P(w|d) = (tf(w,d) + mu * cf(w,C) / |C|) / (|d| + mu)
Navg = sum(DocLength.values()) / len(DocLength)
Mu = 0.3 * Navg
print(f"Navg = {Navg:.2f}, mu = {Mu:.2f}")

def Score(Query, Doc):
    Result = 1.0
    for Term in Query:
        if Term not in VocabCollection:
            continue                      # skip words absent from the whole collection
        Pc = Cf.get(Term, 0) / CollectionLength
        Result *= (Tf[Doc].get(Term, 0) + Mu * Pc) / (DocLength[Doc] + Mu)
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
