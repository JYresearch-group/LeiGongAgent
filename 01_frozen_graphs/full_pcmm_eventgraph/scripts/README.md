# `graphs/full/scripts/` — graph construction dependencies

`build_frozen_graph_4329.py` in the parent directory mirrors the ordered-mode builder of the 30-document diagnostic graph. The upstream modules it corresponds to are kept here for reference:

- `event_graph.py` — the shared rule-based builder (`build_graph(documents, predictions, mode)` for `entity|unordered|ordered`), emitting the same 9 node kinds and 23 predicates as the full graph.
- `graph_pipeline.py` — pipeline wrapper.

Note: `build_frozen_graph_4329.py` reads its inputs from `LeiGong_E2E_Benchmark_Source_Package/corpus/` in the original project layout. In this repository the equivalent inputs are `data/corpus/all_text_event_pairs.jsonl` and `data/corpus/corpus_index_1672.jsonl`; adjust the `CORPUS` / `INDEX` constants (or recreate the relative layout) before re-running.
