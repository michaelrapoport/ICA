![ICA banner](assets/banner.png)

# ICA

**Integrative Cognitive Architecture (ICA) — a modular blueprint and early-stage Python prototype for consciousness-driven cognitive systems.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![Python](https://img.shields.io/badge/Python-3.x-3776ab)](app.py) [![Sponsor](https://img.shields.io/badge/Sponsor-GitHub%20Sponsors-ea4aaa)](https://github.com/sponsors/michaelrapoport)

ICA combines an 8-module architectural specification (`structure..txt`), a microservices technology mapping (`development_approach.txt`), a long-horizon research roadmap (`technology_roadmap.txt`), and a Python prototype (`app.py`) modeling global workspace broadcasting, distributed resource allocation, multimodal attention, and hierarchical memory.

## What Makes It Different

- **Global Workspace core (`GlobalWorkspace`):** Uses Apache Kafka producer/consumer topics (`global_topic`) and performance-weighted attention integration to broadcast and unify signals across registered cognitive modules.
- **Reinforcement-learned meta-control (`MetaControl`):** Pairs Ray actor execution (`@ray.remote`) with a Stable-Baselines3 PPO agent and custom `ResourceAllocationEnv` to rebalance module compute weights.
- **Multimodal attention (`FocusDirector`):** Fuses 2D visual CNN features and 1D audio CNN features through a 6-layer PyTorch `TransformerEncoder` to score cross-modal attention.
- **Multi-tier memory (`HierarchicalMemory`):** Combines Redis short-term key expiration, MongoDB long-term persistence, a NetworkX semantic graph, episodic buffers, and a 7-slot working memory.
- **Honest prototype status:** `app.py` is an exploratory research draft (currently incomplete/truncated inside `SocialEmotionalModule.get_social_context` and using random placeholder embeddings in `get_embeddings`), accompanied by text design specifications rather than a packaged distribution.

## Key Capabilities

- **Architectural specification (`structure..txt`):** Defines Core Processing, Perception & Attention, Memory & Learning, Language & Communication, Social & Emotional Intelligence, Introspection & Creativity, Embodiment Interface, and External Interface layers.
- **Implementation blueprint (`development_approach.txt`):** Maps each subsystem to concrete open-source infrastructure (Kafka, Ray, APScheduler, OpenCV, librosa, Redis, MongoDB, PyTorch, Transformers, NetworkX, FastAPI).
- **Prototype modules (`app.py`):** Implements `GlobalWorkspace`, `MetaControl`, `ResourceAllocationEnv`, `TemporalScheduler`, `FocusDirector`, `HierarchicalMemory`, `LanguageProcessor` (`GPT2LMHeadModel` / `BertModel`), and `SocialEmotionalModule`.
- **Exploratory roadmap (`technology_roadmap.txt`):** Catalogs speculative hardware and algorithmic research directions.

## Tech Stack

- **Core & Scheduling:** Python, Apache Kafka (`kafka-python`), Ray, APScheduler
- **Deep Learning & NLP:** PyTorch, Hugging Face `transformers` (`gpt2`, `bert-base-uncased`), Stable-Baselines3, Gym
- **Memory & Graphs:** Redis, MongoDB (`pymongo`), NetworkX, scikit-learn, SciPy, NumPy
- **Planned Ecosystem (`development_approach.txt`):** OpenCV, librosa, PyMC3, Open3D, FastAPI, Prometheus, Docker/Kubernetes

## Quick Start

> **Note:** This repository does not include a `requirements.txt` or `pyproject.toml`, and `app.py` is an incomplete prototype that ends mid-method at line 315 and requires running Kafka, Redis, and MongoDB services.

1. Inspect the architecture and design notes:
   - `structure..txt` — module hierarchy and sub-module responsibilities
   - `development_approach.txt` — technology stack and microservices rollout steps
   - `technology_roadmap.txt` — long-term research concepts
2. Review `app.py` before installing dependencies (`ray`, `torch`, `transformers`, `kafka-python`, `redis`, `pymongo`, `stable-baselines3`, `apscheduler`, `networkx`, `scikit-learn`, `scipy`, `gym`, `opencv-python`, `librosa`, `pymc3`) or completing `SocialEmotionalModule`.

## Modes & Variants

- **Design Specifications:** `structure..txt`, `development_approach.txt`, and `technology_roadmap.txt`.
- **Prototype Implementation:** `app.py` implementing the Core Processing, Perception/Attention, Memory/Learning, Language, and partial Social/Emotional modules.

## Support

- **GitHub Sponsors:** https://github.com/sponsors/michaelrapoport
- **Buy Me a Coffee:** https://www.buymeacoffee.com/michaelrapoport
- **Ko-fi:** https://ko-fi.com/michaelrapoport
- **Crypto:**
  - **USDT:** `TRcCpEQnsUTQWg4axgpqmEkkh99uSP8rdC`
  - **FARTCOIN:** `CEA4ngqYSPNMSK381StNp13g6bioNCHBgATJzQYZNAAa`
  - **USDC:** `CEA4ngqYSPNMSK381StNp13g6bioNCHBgATJzQYZNAAa`
  - **ETC:** `0xdfd9ACEF59E0A7ed2F9911BdEEe59301Fae5e79c`

## Author & License

- **Author:** **Michael Rapoport** — michaelrapoport@gmail.com · https://github.com/michaelrapoport
- **License:** MIT License — see [LICENSE](LICENSE) for full text.