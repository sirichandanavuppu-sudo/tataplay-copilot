import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from uuid import uuid4
from llm_client import call_llm

import chromadb
import pandas as pd
from chromadb.utils import embedding_functions

import mock_llm

POLICY_DIR = Path("data/policies")

REJECTION_THRESHOLD = 0.3188
FALLBACK = "I don't have enough information to answer that."

GROUNDED_PROMPT = (
    "POLICY ASSISTANT. Answer using only the context below. "
    "If the context does not contain the answer, say "
    "I don't have enough information to answer that."
)

UNGROUNDED_PROMPT = "POLICY ASSISTANT. Answer the question."


def format_context(matches):
    """Put each source filename on its own line before its chunk."""
    return "\n\n".join(
        f"[{match['source']}]\n{match['text']}"
        for match in matches
    )


def answer_from_matches(question, matches):
    """Answer from retrieved policy chunks when the best match qualifies."""
    if not matches or matches[0]["similarity"] < REJECTION_THRESHOLD:
        return FALLBACK, []

    reply = call_llm([
        {"role": "system", "content": GROUNDED_PROMPT},
        {
            "role": "user",
            "content": f"CONTEXT:\n{format_context(matches)}\nQUESTION:\n{question}",
        },
    ])
    sources = list(dict.fromkeys(match["source"] for match in matches))
    return reply, sources


def answer(question):
    """Return a grounded reply and the policy sources supplied to the model."""
    return answer_from_matches(question, retrieve(question, k=3))


def contains_fact(text, expected_fact):
    """Check for the expected fact while allowing line breaks and case changes."""
    normalized_text = " ".join(text.casefold().split())
    normalized_fact = " ".join(expected_fact.casefold().split())
    return normalized_fact in normalized_text


def evaluate_answers(index, questions):
    """Compare grounded and ungrounded answers and save the evaluation."""
    results = []

    mock_llm.reset()
    for row in questions.itertuples(index=False):
        matches = index.retrieve(row.question)
        grounded, _ = answer_from_matches(row.question, matches)
        results.append({
            "question": row.question,
            "expected_file": row.expected_file,
            "top1_source": matches[0]["source"],
            "top1_similarity": matches[0]["similarity"],
            "hit_at_3": any(
                match["source"] == row.expected_file for match in matches
            ),
            "grounded_answer": grounded,
        })

    mock_llm.reset()
    for result in results:
        result["ungrounded_answer"] = call_llm([
            {"role": "system", "content": UNGROUNDED_PROMPT},
            {"role": "user", "content": result["question"]},
        ])

    output_path = Path("outputs/rag_eval.csv")
    output_path.parent.mkdir(exist_ok=True)
    pd.DataFrame(results).to_csv(output_path, index=False)

    correct = 0
    fallback_count = 0
    answerable_count = 0
    for row, result in zip(questions.itertuples(index=False), results):
        if row.expected_file:
            answerable_count += 1
            correct += int(contains_fact(result["grounded_answer"], row.expected_fact))
        else:
            fallback_count += int(result["grounded_answer"] == FALLBACK)

    unanswerable_count = len(results) - answerable_count
    invented_replies = {result["ungrounded_answer"] for result in results}
    print(f"\nGrounded answers with the expected fact: {correct} of {answerable_count}")
    print(f"Unanswerable questions given the fallback: {fallback_count} of {unanswerable_count}")
    print(f"Distinct ungrounded replies: {len(invented_replies)}")
    for reply in sorted(invented_replies):
        print(f"Ungrounded reply: {reply}")
    print(f"Saved {len(results)} rows to {output_path}")


def compare_chunk_sizes(index, policies, questions):
    """Measure fact retrieval and grounded answers for both chunk sizes."""
    small_index = PolicyIndex(policies, size=200, overlap=30)
    answerable = questions.loc[questions["expected_file"].ne("")]

    print("\nChunk size comparison")
    print("Size/overlap | Chunks | Facts in top 3 | Grounded answers with fact")
    for label, policy_index in [("400/60", index), ("200/30", small_index)]:
        mock_llm.reset()
        retrieval_hits = 0
        answer_hits = 0
        for row in answerable.itertuples(index=False):
            matches = policy_index.retrieve(row.question)
            retrieval_hits += int(any(
                contains_fact(match["text"], row.expected_fact)
                for match in matches
            ))
            grounded, _ = answer_from_matches(row.question, matches)
            answer_hits += int(contains_fact(grounded, row.expected_fact))

        chunks = sum(policy_index.chunk_counts.values())
        total = len(answerable)
        print(f"{label} | {chunks} | {retrieval_hits}/{total} | {answer_hits}/{total}")

def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping pieces without a duplicate-only tail."""
    if not 0 <= overlap < size:
        raise ValueError("Overlap must be at least zero and smaller than size.")

    return [
        text[start:start + size]
        for start in range(0, len(text) - overlap, size - overlap)
    ]


def load_policies():
    """Read the policy files in alphabetical order."""
    return {
        path.name: path.read_text(encoding="utf-8")
        for path in sorted(POLICY_DIR.glob("*.txt"))
    }


class PolicyIndex:
    """Store policy chunks in Chroma and find the closest chunks."""

    def __init__(self, policies, size=400, overlap=60):
        """Create an in-memory index with cosine distance."""
        embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        self.client = chromadb.Client()
        self.collection = self.client.create_collection(
            name=f"policies-{size}-{overlap}-{uuid4().hex}",
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=embedding_function,
        )

        ids, documents, metadata = [], [], []
        self.chunk_counts = Counter()

        for source, text in policies.items():
            for chunk_number, chunk in enumerate(chunk_text(text, size, overlap)):
                ids.append(f"{source}:{chunk_number}")
                documents.append(chunk)
                metadata.append({"source": source, "chunk": chunk_number})
                self.chunk_counts[source] += 1

        self.collection.add(ids=ids, documents=documents, metadatas=metadata)

    def retrieve(self, query, k=3):
        """Return the source, cosine similarity, and text for each match."""
        result = self.collection.query(
            query_texts=[query],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

        return [
            {"source": metadata["source"], "similarity": 1 - distance, "text": text}
            for metadata, distance, text in zip(
                result["metadatas"][0],
                result["distances"][0],
                result["documents"][0],
            )
        ]


@lru_cache(maxsize=1)
def default_index():
    """Build the 400-character policy index the first time it is needed."""
    return PolicyIndex(load_policies())


def retrieve(query, k=3):
    """Search the default policy index."""
    return default_index().retrieve(query, k)


def keywords(text):
    """Return unique lowercase words after removing the mock's stop words."""
    return set(re.findall(r"[a-z]+", text.lower())) - mock_llm.STOP


def keyword_source(question, policy_words):
    """Pick the file with the most shared words, breaking ties alphabetically."""
    question_words = keywords(question)
    return max(
        sorted(policy_words),
        key=lambda source: len(question_words & policy_words[source]),
    )


def main():
    """Compare meaning-based retrieval with the keyword baseline."""
    index = default_index()
    policy_words = {
        source: keywords(text) for source, text in load_policies().items()
    }
    questions = pd.read_csv("data/raw/policy_eval.csv", keep_default_na=False)

    print("Chunks per policy:")
    for source, count in sorted(index.chunk_counts.items()):
        print(f"{source}: {count}")
    print(f"Total chunks: {sum(index.chunk_counts.values())}")

    top1_hits = 0
    top3_hits = 0
    keyword_hits = 0
    answerable_scores = []
    unanswerable_scores = []

    print("\nQuestion results")
    for row in questions.itertuples(index=False):
        matches = index.retrieve(row.question)
        first = matches[0]
        print(
            f"{first['similarity']:.3f} | {first['source']} | {row.question}"
        )

        if row.expected_file:
            answerable_scores.append(first["similarity"])
            top1_hits += int(first["source"] == row.expected_file)
            top3_hits += int(any(hit["source"] == row.expected_file for hit in matches))
            keyword_hits += int(
                keyword_source(row.question, policy_words) == row.expected_file
            )
        else:
            unanswerable_scores.append(first["similarity"])

    total = len(answerable_scores)
    print(f"\nCorrect file in top 3: {top3_hits} of {total}")
    print(f"Correct file at top 1: {top1_hits} of {total}")
    print(f"Keyword baseline top 1: {keyword_hits} of {total}")
    print(f"Answerable similarity range: {min(answerable_scores):.3f} to {max(answerable_scores):.3f}")
    print(f"Answerable mean similarity: {sum(answerable_scores) / total:.3f}")
    print(f"Unanswerable similarity range: {min(unanswerable_scores):.3f} to {max(unanswerable_scores):.3f}")

    threshold = (min(answerable_scores) + max(unanswerable_scores)) / 2
    print(f"Midpoint threshold: {threshold:.4f}")
    evaluate_answers(index, questions)
    compare_chunk_sizes(index, load_policies(), questions)


if __name__ == "__main__":
    main()