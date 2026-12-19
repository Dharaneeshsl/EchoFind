# EchoFind model results

This checkout does not include an FMA-Small training checkpoint, retrieval index, or benchmark artifacts. Run the training and evaluation commands in [README.md](README.md) to generate results for a specific encoder.

The historical linear-probe numbers based on track IDs did not measure genre classification. The current linear probe requires real FMA genre labels. The retrieval benchmark reports its sample counts and uses noise measured relative to each query's signal.
