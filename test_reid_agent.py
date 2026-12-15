
import numpy as np

from app.agents.reid_agent import DINOv2ReIDAgent


agent = DINOv2ReIDAgent()

print("\n========== DINOv2 RE-ID TEST ==========")

# Generate test embeddings.
# These test the registry functions, not real animal recognition.
embedding_a = np.random.randn(768).astype(np.float32)
embedding_a /= np.linalg.norm(embedding_a)

embedding_b = embedding_a.copy()

# Create first identity
result_a = agent.assign_identity(
    species="elephant",
    embedding=embedding_a
)

print("First identity:", result_a)

# Match the same embedding to the existing identity
result_b = agent.assign_identity(
    species="elephant",
    embedding=embedding_b
)

print("Second identity:", result_b)

# Test leopard support
result_c = agent.assign_identity(
    species="leopard",
    embedding=embedding_a
)

print("Leopard identity:", result_c)

agent.save()

print("\nRegistry summary:")
print(agent.get_registry_summary())

print("\nRe-ID agent test completed.")
