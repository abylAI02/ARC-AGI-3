# V3.4 changes

- Added `evidence_gated_qahs_s5.py`.
- Added `arbitration` benchmark condition.
- LLM is default decision source on disagreements.
- QAHS proposal is independent by default (`qahs_proposal_llm_weight=0`).
- QAHS overrides only when its evidence advantage exceeds `override_margin` (default 0.08).
- Same posterior-based scoring function is used for LLM and QAHS first actions.
- Added arbitration telemetry and tests.
- Preserved V3.2 QAHS and V3.3 collaborative implementations unchanged.
