import math
import zlib


class E5Embedder:
    """Real multilingual embeddings, run locally so no text leaves the server."""

    def __init__(self, model_name="intfloat/multilingual-e5-base"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
        self.dim = self.model.get_sentence_embedding_dimension()

    def _encode(self, texts):
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def embed_passages(self, texts):
        return self._encode([f"passage: {t}" for t in texts])

    def embed_query(self, text):
        return self._encode([f"query: {text}"])[0]


class HashingEmbedder:
    """TESTS ONLY. Matches spelling, not meaning. Never use in deployment."""
    model_name = "test-hashing"
    dim = 512

    def embed_query(self, text):
        vec = [0.0] * self.dim
        padded = f"  {text.lower()}  "
        for i in range(len(padded) - 2):
            vec[zlib.crc32(padded[i:i + 3].encode()) % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_passages(self, texts):
        return [self.embed_query(t) for t in texts]
