Feature: Retrieval-augmented prompts over real embeddings
  As a maintainer of the pipeline
  I want to index documents, retrieve the closest ones and render them into a prompt
  So that LLM calls get relevant, deterministic context

  @fake @live-local
  Scenario: Retrieved documents are rendered into a prompt best first
    Given an Ollama embedder for model "nomic-embed-text"
    When I index the following documents for retrieval:
      | id    | text                                             |
      | paris | Street photography in Paris cafes and boulevards |
      | night | Night city lights captured with long exposures   |
      | macro | Macro shots of insects and garden flowers        |
      | birds | Birds in flight and other wildlife               |
    Then retrieving 2 documents for "a Paris cafe at night" returns exactly these ids:
      | id    |
      | paris |
      | night |
    And augmenting a prompt with 2 documents for "a Paris cafe at night" renders:
      """
      Context:
      - Street photography in Paris cafes and boulevards
      - Night city lights captured with long exposures
      Question: a Paris cafe at night
      """
