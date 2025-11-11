import os
from typing import Iterable, List

import litellm
import weaviate
from dotenv import load_dotenv
import asyncio
from sentence_transformers import SentenceTransformer


COLLECTION_NAME = "Document"

SCHEMA = {
    "class": COLLECTION_NAME,
    "description": "A collection of text documents",
    "vectorizer": "none",
    "properties": [
        {
            "name": "title",
            "dataType": ["text"],
            "description": "The title of the document",
        },
        {
            "name": "content",
            "dataType": ["text"],
            "description": "The content of the document",
        },
    ],
}


def ensure_collection(client: weaviate.WeaviateClient) -> None:
    if not client.collections.exists(COLLECTION_NAME):
        client.collections.create_from_dict(SCHEMA)


class Embedder:
    def __init__(self) -> None:
        self._model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    def encode_one(self, text: str) -> List[float]:
        return self._model.encode(text).tolist()

    def encode_many(self, texts: Iterable[str]) -> List[List[float]]:
        return self._model.encode(list(texts)).tolist()


def ingest_documents(collection: weaviate.collections.Collection, docs: Iterable[dict], embedder: Embedder) -> None:
    for doc in docs:
        vector = embedder.encode_one(doc["content"])
        collection.data.insert(doc, vector=vector)


def retrieve_context(collection: weaviate.collections.Collection, query: str, embedder: Embedder, limit: int = 3) -> List[dict]:
    query_vector = embedder.encode_one(query)
    result = collection.query.near_vector(near_vector=query_vector, limit=limit)
    if not result.objects:
        return []
    return [obj.properties for obj in result.objects]


async def ask_deepseek(context: str, question: str) -> str:
    response = await litellm.acompletion(
        model="deepseek/deepseek-reasoner",
        messages=[
            {"role": "system", "content": "Answer the following question based on the provided context."},
            {"role": "user", "content": f"Context: {context}\n\nQuestion: {question}"},
        ],
    )
    return response["choices"][0]["message"]["content"]


async def main() -> None:
    load_dotenv()

    documents = [
        {"title": "Doc 1", "content": "This is the content of document 1."},
        {"title": "Doc 2", "content": "This is the content of document 2."},
    ]

    embedder = Embedder()

    with weaviate.connect_to_local() as client:
        ensure_collection(client)
        collection = client.collections.get(COLLECTION_NAME)

        ingest_documents(collection, documents, embedder)

        question = "What is the content of document 1?"
        retrieved_docs = retrieve_context(collection, question, embedder)
        context = "\n\n".join(doc["content"] for doc in retrieved_docs)

        if not context:
            print("No documents found for the query.")
            return

        answer = await ask_deepseek(context, question)
        print(f"answer: {answer}")


if __name__ == "__main__":
    asyncio.run(main())
