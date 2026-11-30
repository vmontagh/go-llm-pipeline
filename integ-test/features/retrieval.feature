Feature: Retrieval-augmented prompts over real embeddings
  As a developer building LLM prompts
  I want the documents closest to a question placed in the prompt
  So that the model answers from relevant context, the same way every run

  "Best first" means highest cosine similarity first, ties broken by id.

  Background:
    Given an Ollama embedder for model "nomic-embed-text"
    And these documents were indexed for retrieval:
      | id    | text                                             |
      | paris | Street photography in Paris cafes and boulevards |
      | night | Night city lights captured with long exposures   |
      | macro | Macro shots of insects and garden flowers        |
      | birds | Birds in flight and other wildlife               |

  # With nomic-embed-text the question scores about 0.71 against paris,
  # 0.59 against night and at most 0.47 against the others.
  @fake @live-local
  Scenario: The documents closest to a question are retrieved best first
    When I retrieve 2 documents for "a Paris cafe at night"
    Then the retrieved ids should be exactly:
      | id    |
      | paris |
      | night |

  @fake @live-local
  Scenario: Retrieved documents are rendered into the prompt best first
    When I augment a prompt with 2 documents for "a Paris cafe at night"
    Then the prompt should be:
      """
      Context:
      - Street photography in Paris cafes and boulevards
      - Night city lights captured with long exposures
      Question: a Paris cafe at night
      """

  # The unrelated question scores at most about 0.42 against any document,
  # while relevant documents score 0.59 or more, so 0.5 separates them.
  @fake @live-local
  Scenario: A question unrelated to every document gets no context
    Given only documents scoring at least 0.5 are kept
    When I retrieve 2 documents for "quarterly tax invoice due"
    Then no documents should be retrieved
