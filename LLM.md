LLM ( Large Language Model )



An LLM is a machine learning model trained on large amounts of text and other data to recognize patterns, predict tokens and generate responses.

ex: GPT, Claude, Gemini, Llama



An LLM converts text into tokens, maps those tokens into numerical vectors and processes those vectors through neural network layers.



for example: 

user input: I love programming



A tokenizer might split it into tokens, which are assigned token IDs. The model then converts those IDs into vectors and processes them mathematically.



The model learns relationships and patterns from training data. It can represents context and meaning in useful ways, but this is not the same as human understanding or consciousness.





GPT ( Generative Pre-Trained Transformer )

Generative - generate new content, one token at a time

Pre-trained - Learns patterns from large datasets before being adapted for specific tasks

Transformer - Neural network architecture used to process sequences and relationships between tokens



transformer - 

A Transformer is a deep learning architecture introduced in the 2017 research paper Attention is All You Need.



It uses an attention mechanism to identify relationships between different tokens in a sequences.





Important distinction:

\- Transformer = Neural network architecture 

\- Hugging Face Transformers = Python library containing implementations of transformer-based models and tools.



installing the library using:

pip install--upgrade transformers 



How does a Transformer work?



\-> Text to LLM response 

&#x20;                           User Input ( "Explain Python" )

&#x20;                                |

&#x20;                                V

&#x20;                          1.Tokenization

&#x20;               ( Split text into tokens and assign token IDs )

&#x20;                                |

&#x20;                                V

&#x20;                          2.Token Embeddings

&#x20;               ( Convert token IDs into numerical vectors )

&#x20;                                |

&#x20;                                V

&#x20;                         3.Positional Information

&#x20;                 ( Represent the position/order of tokens )

&#x20;                                |

&#x20;                                V

&#x20;                         4.Tranformer Layers

&#x20;                 ( Self-attention + feed-forward neural networks )

&#x20;                                |

&#x20;                                V

&#x20;                         5.Output Probabilities

&#x20;                       ( Predict possible next tokens )

&#x20;                                |

&#x20;                                V

&#x20;                         6. Token generation

&#x20;                       ( Select a token and repeat the process )

&#x20;                                |

&#x20;                                V

&#x20;                     final response ( python is a programming lang )





&#x20;                            

Explaination:



**Step1: Tokenization : A token is a piece of text. It can be:**

\- A complete word

\- Part of a word

\- A number

\- Punctuation

\- A space or other text fragment, depending on the tokenizer



ex:



Input:  I love Python!



Tokens: \["I", " love", " Python", "!"]



Token IDs: \[40, 1254, 9821, 0]



The actual token IDs depend on the model's tokenizer



What is tokenizer?

\-> A tokenizer is a component that converts raw into tokens and maps tokens to numerical IDs. It can also convert token IDs into readable text.



Why should AI engineer care about tokens?

1. Cost: Many LLm APIs charge based on input and output usage.
2. Speed: Model tokens generally mean more computation and potentially higher latency.
3. Limits: Model context window are measured in tokens.
4. Text processing: Tokenization affects how text is split and handled by models.

Your 1 token \~\~ 0.75 English word estimate is fine as a rough rule or thumb, but never rely on it for exact calculations.



**Step 2: Token Embeddings : After tokenization, the model looks up a learned numerical vector for each token ID.**



ex:



"Cat" → \[0.21, 0.45, -0.18, 0.73, ...]



"Dog" → \[0.19, 0.42, -0.15, 0.69, ...]



This process is called **token embedding**.



The model learns representations during training. The are used as the numerical input to the Transformer layers





**Step 3: Positional Information/Positional Encoding** 



why is positional information necessary?

consider - the cat chased the dog, the dog chased the cat.

the words are similar but their order changes the meaning.



The model therefore needs information about where tokens occur in the sequence.



In the original Transformer architecture, positional encoding were added to token embeddings.

Modern architectures can use different approaches, including Rotary Positional Embeddings (RoPE)



\[Interview point: Positional information helps a Transformer account for token order and relationships between positions.





**Step 4: Self-Attention : It helps the model determine which other tokens are relevant when processing a particular token.**



It is one the most important concepts in Transformer architecture.



ex: The animal didn't cross road because it was tired.



why does "it" refer to? the animal



Self-attention helps the model assign importance to relevant tokens based on the context. 



the mechanism uses three important components.

Component	Full form	Purpose

Q	         Query	        What information am I looking for?

K	         Key	        What information does each token offer?

V	         Value	        What information should be passed forward?





The attention calculation is commonly expressed as:

\\\[

Attention(Q,K,V)=

softmax\\left(\\frac{QK^T}{\\sqrt{d\_k}}\\right)V

\\]





Multi-head attention: Instead of using just one attention operation, the model uses multiple attention heads so it can learn different relationships in parallel.





**Step 5: Feed-Forward Neural Network : Its job is to transform the representations and learn additional pattern**



A Transformer block typically includes:

\- Self-attention.

\- Feed-forward network.

\- Residual connections.

\- Layer normalization.





Many Transformer blocks are stacked together to form a large model.



**Step 6: Predict the next token** 



After processing the input, the model produces scores called logits for possible next tokens.



These scores are converted into probabilities using SoftMax.

For example:

Possible next token	Illustrative probability

Language	         60%

Framework	         25%

Application	         15%





The model selects a token according to its decoding strategy.



Then it repeats the process to generate the next token, continuing until it reaches a stopping condition or output limit.



This is called autoregressive generation in GPT-style models.





**How are LLMs trained?**



An LLM doesn't become intelligent simply by reading documents. It goes through a training process in which its parameters (weights) are adjusted to learn patterns in data.





A simplified training process:



&#x20;                  Large Training Dataset

&#x20;       ( Books, articles, websites, code and other data)

&#x20;                           |

&#x20;                           V

&#x20;                     1.Pre-Training

&#x20;    (Learn language patterns and predict the next tokens)

&#x20;                           |

&#x20;                           V

&#x20;                  2.Supervised Fine-Tuning (SFT)

&#x20;         (Learn from ex. of instructions and good responses)

&#x20;                           |

&#x20;                           V

&#x20;               3.Alignment/Preference Training

(Improve helpfulness, safety and response quality using human or AI preference)

&#x20;                           |

&#x20;                           V

&#x20;                Instruction-following Model





A. Pre-training : The model is trained on a large dataset and learns to predict the next token.



ex:



Input:  I am learning Python because



Target: I want to build applications.



The model learns patterns by repeatedly predicting tokens and adjusting its weights to reduce prediction errors.



B. Supervised Fine-Tune (SFT) 



After pre-training, a model can be trained on examples of instructions and expected answers.



ex:



Instruction:

Explain what Python is.



Expected response:

Python is a high-level programming language...



C. Preference Training/Alignment 



The training process encourage the model to produce responses that align better with desired behavior.



Techniques include RLHF (Reinforcement Learning from Human Feedback) and other preference-optimization methods.



\[Interview answer: Pre-training teaches the model general patterns, supervised fine-tuning improves instruction following, and alignment training helps improve response quality and behavior. ]





**What are Vector Embeddings - An embedding is a numerical representation of data in a multidimensional vector space.**



It can represent: Text, Images, Audio, Video 



The purpose is to represent useful features and relationships in a form that ML systems can process.



for ex:



"I love programming"

&#x20;       ↓

Embedding Model

&#x20;       ↓

\[0.23, 0.56, -0.12, 0.88, ...]





Similar meanings can have vectors that are close to each other in the embedding space.



Example:

\- "I love programming."

\- "I enjoy writing code."

These sentences may have similar embeddings even though their exact words are different.



What are embeddings used for?

1. Semantic search
2. RAG applications
3. Recommendation systems
4. Document similarity
5. Clustering and classification







&#x20;     **Token embeddings**



**Used internally by language models**

**Represent individual tokens in model input**

**Help Transformer layers process text**

**Part of the LLM architecture**





&#x09;**Semantic embeddings**



**Commonly generated by dedicated embedding models**

**Represent text, sentences or documents**

**Help search and compare semantic similarity**

**Commonly used in RAG and vector search**





For example:

\- A GPT model uses token embeddings internally to process a sentence.

\- An embedding model such as OpenAI text-embedding-3-small can convert an entire sentence into a vector for semantic search.

They are related concepts, but they are not interchangeable.





Embedding model - python implementation





1. install the library



pip install openai python-dotenv



2\. create .env file



OPENAI\_API\_KEY=your\_actual\_api\_key



3\. python code



from openai import OpenAI

from dotenv import load\_dotenv



load\_dotenv()



client = OpenAI()



response = client.embeddings.create(

&#x20;   input="Cat loves milk",

&#x20;   model="text-embedding-3-small"

)



embedding = response.data\[0].embedding



print(embedding)

print("Vector dimensions:", len(embedding))



What happens here?

1\. OpenAI() creates the API client and reads your API key from the environment.

2\. embeddings.create() sends your text to the embedding model.

3\. The model converts your text into a numerical vector.

4\. response.data\[0].embedding retrieves that vector.





How does this connect to RAG



Use a compatible embedding model for both document and query embedding so they occupy the same vector space.





What is a Context Window - A context window is the maximum number of tokens a model can process within a given request or conversation context



It can include:

\- System instructions.

\- User messages.

\- Previous conversation history.

\- Retrieved RAG documents.

\- Tool descriptions and results.

\- The model's generated output, depending on the model's accounting rules.





Example

Suppose a model has a context window of 100,000 tokens.



You send:

\- System instructions: 5,000 tokens.

\- Conversation history: 20,000 tokens.

\- User question: 2,000 tokens.

\- Retrieved documents: 30,000 tokens.

Total input = 57,000 tokens.



The remaining capacity must accommodate generated output and any other context the model requires.



**Context Window**



**Information available to the model in its current context**

**Has a token limit**

**Used for current processing**

**Example: Previous messages in a conversation**





**Memory** 



**Information retained for possible future use**

**May be stored outside the current prompt**

**Used to preserve useful information over time**

**Example: User preferences stored in a database**





Context window examples

The figures below are API/model specifications, not necessarily the limits of every consumer chat interface.



Model	                          Context window

GPT-5.5	                          1,050,000 tokens

Claude Opus 4.7	                  1,000,000 tokens (API specification)

Gemini 3.1 Pro	                  1,000,000 tokens







Sources: OpenAI model documentation, Anthropic model documentation and Google DeepMind model information



One caution: Claude's available context can differ between API and consumer chat products. Always check the exact model, product and plan before quoting a limit





Types of Transformer architectures

1. Encoder-only  
- Reads input and create contextual representations
- Commonly used for classification and understanding tasks
- Ex: BERT
2. Decoder-only
- Predicts the next token using previous token
- Commonly used for text generation and conversational LLMs
- Ex: GPT-style models and Llama models
3. Encoder-Decoder

&#x20;  - Encoder processes the input

&#x20;  - Decoder generates the output using encoded information

&#x20;  - Commonly used for translation and text-to-text tasks

&#x20;  - Ex: T5





Parameters - Learned numerical weights of a model ex. model parameter

Weights - Values adjusted during training   ex. Neural network weights

Inference - Using a trained model to generate predictions ex. asking ChatGPT a question

Logits  - Raw scores for possible next tokens  ex. Scores before SoftMax

SoftMax - converts logits into probabilities ex. Probability distribution

Autoregressive generation - Generates tokens sequentially  ex. GPT writing a paragraph

Temperature - controls randomness in token selection  ex. lower temperature = more predictable

Top-P - Limits token selection to a probability mass.  ex. Nucleus smapling

Hallucination - Model produces unsupported or incorrect information 

Fine-tuning - Further trains a model for a particular task. ex. Domain-specific assistant

Multimodal AI - Works with multiple data types  ex.text, image, audio and video





**A. Temperature - Temperature influences how predictable or varied the model's** output is

* Lower Temperature: More predictable responses.
* Higher Temperature: More varied responses

ex:

Question: "Give me a name for my AI project."

\- Low temperature: More conventional suggestions.

\- High temperature: More varied and creative suggestions.

Temperature does not guarantee correctness.





B. Hallucination - It happens when an LLM produces information that sounds convincing but is incorrect or unsupported

ex:



You ask:



"Who invented a fictional programming language called ABCX?"



The model may invent a person's name rather than admit it doesn't know.



Ways to reduce hallucinations:

\- Use RAG to provide relevant information.

\- Use reliable data sources.

\- Give clear instructions.

\- Validate important outputs.

\- Ask the model to identify missing information rather than guess.



RAG reduces the risk but does not eliminate hallucinations



C. Inference - It means using a trained model to process input and generate an output



Training and inference are different:



Training

Learns patterns by adjusting model weights

Requires training datasets

Computationally intensive

Builds the model's capabilities





**Inference**

**Uses already-trained weights**

**Requires input/prompt**

**Depends on model and request**

**Uses those capabilities**







D. Fine-tuning vs RAG





Fine-tuning

Further trains a model

Changes model weights

Useful for behavior, format and specialized task adaptation

Requires training data and compute





RAG

Retrieves external information

Usually leaves model weights unchanged

Useful for current, private and domain-specific knowledge

Requires document ingestion, embeddings and retrieval



Ex:

* Fine-tuning: Teach a model to consistently respond in you company's preferred support format
* RAG: Give the model access to your company's latest product documentation





E. Multimodal AI  - Traditional text-only LLMs process text, while multimodal models can process combinations of different data types







For example, a user can upload an image and ask:



"Explain what is shown in this image."



The model processes the image and the text question to generate a response.



Common modalities:

\- Text

\- Image

\- Audio

\- Video

