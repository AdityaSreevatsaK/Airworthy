"""The AI libraries that are not supported, and the calls in each that run a model.

Names and call paths were read from each library's source. They are patterns for the rest of a path after the
package, such as `Mistral().chat.complete`, in which `()` stands for a call. See other_libraries.py.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

BEDROCK_SERVICES = ("bedrock-runtime", "bedrock-agent-runtime")
_BEDROCK_CALLS = (
    r"(bedrock-runtime\)\.(converse|converse_stream|invoke_model|invoke_model_with_response_stream)|"
    r"bedrock-agent-runtime\)\.(invoke_agent|invoke_inline_agent|invoke_flow|start_flow_execution|retrieve|"
    r"retrieve_and_generate|retrieve_and_generate_stream|agentic_retrieve_stream|rerank|generate_query|"
    r"optimize_prompt))"
)
_ANY = r"(\w+\.)*"  # the modules inside a package that a name may be imported from


@dataclass(frozen=True)
class Library:
    name: str  # as the report gives it
    calls: re.Pattern[str]
    # Classes and functions that lead to a model. If one is used but no call can be followed, the import is named.
    # Without this, the import alone is enough, because the library does little else.
    models: re.Pattern[str] | None = None


def _library(name: str, calls: str, models: str | None = None) -> Library:
    return Library(name, re.compile(calls), re.compile(models) if models else None)


_LLAMA_LLM = r"llms\.(\w+\.)*(?!ChatMessage|ChatResponse|CompletionResponse|MessageRole|MockLLM|CustomLLM)[A-Z]\w*"
_LLAMA_INDEX = r"(VectorStore|PropertyGraph|KnowledgeGraph|DocumentSummary|Tree|KeywordTable)Index"
_LLAMA_AGENT = r"(FunctionAgent|ReActAgent|CodeActAgent|AgentWorkflow|AgentRunner|OpenAIAgent)"
_KERNEL_SERVICE = r"\w*(ChatCompletion|TextCompletion|TextEmbedding|AudioToText|TextToAudio|TextToImage)"
_HAYSTACK_MODEL = (
    r"components\.(generators|embedders|agents)\.(\w+\.)*(?!Mock)([A-Z]\w*(Generator|Embedder)|LLM|Agent)"
)
_DSPY_MODULE = (
    r"(\w+\.)*(Predict|ChainOfThought|ReAct|ReActV2|ProgramOfThought|CodeAct|MultiChainComparison|BestOfN|Refine|"
    r"RLM|Parallel|LM|Embedder)"
)
_AGENTCHAT = (
    r"(\w+\.)*(AssistantAgent|SocietyOfMindAgent|RoundRobinGroupChat|SelectorGroupChat|Swarm|MagenticOneGroupChat|"
    r"GraphFlow)"
)
_RUNS_TEAM = r"(run|run_stream|on_messages|on_messages_stream)"
_GENERATING_MODEL = (
    r"(\w+\.)*\w*(ForCausalLM|LMHeadModel|ForConditionalGeneration|ForSeq2SeqLM|ForSpeechSeq2Seq|ForVision2Seq|"
    r"ForImageTextToText|ForMultimodalLM)\.from_pretrained"
)
# These load a model but may not run it, so they count only if something in the file is asked to `generate`.
NEEDS_GENERATE = re.compile(rf"transformers\.{_GENERATING_MODEL}")

# Imported package -> what is known about it. Some libraries come in several packages.
LIBRARIES: dict[str, Library] = {
    "litellm": _library(
        "litellm",
        r"(\w+\.)*((Router\(\)\.)?(a?(completion|text_completion|responses|embedding|image_generation|"
        r"transcription|speech|moderation|rerank)(_with_retries)?|a?batch_completion\w*)|"
        r"(LiteLLM|Router)\(\)\.chat\.completions\.a?create)",
    ),
    "google.genai": _library(
        "google-genai",
        r"(client\.)?Client\(\)\.(aio\.)?(models\.(generate_(content|content_stream|images|videos)|"
        r"embed_content|edit_image|upscale_image)|chats\.create\(\)\.send_message(_stream)?|"
        r"interactions\.create|live\.connect)",
    ),
    "google.generativeai": _library(
        "google.generativeai",
        r"((\w+\.)*GenerativeModel(\.from_cached_content)?\(\)\.(generate_content|start_chat\(\)\.send_message)|"
        r"embed_content)(_async)?",
    ),
    "mistralai": _library(
        "mistralai",
        r"(\w+\.)*Mistral(Client|AsyncClient)?\(\)\.(chat(_stream)?|embeddings|"
        r"((chat|agents|fim)\.(complete|stream|parse|parse_stream)|embeddings\.create|ocr\.process|"
        r"conversations\.(start|append)(_stream)?)(_async)?)",
    ),
    "cohere": _library(
        "cohere",
        r"(\w+\.)*(Async)?\w*Client(V2)?\(\)\.(v2\.)?"
        r"(chat|chat_stream|generate|generate_stream|embed|rerank|classify|summarize)",
    ),
    "ollama": _library("ollama", r"((Async)?Client\(\)\.)?(chat|generate|embed|embeddings)"),
    # The AWS packages count only in a file that names one of the services above.
    "boto3": _library("boto3 (Amazon Bedrock)", rf"((session\.)?Session\(\)\.)?client\({_BEDROCK_CALLS}"),
    "aioboto3": _library("aioboto3 (Amazon Bedrock)", rf"((session\.)?Session\(\)\.)?client\({_BEDROCK_CALLS}"),
    "aiobotocore": _library(
        "aiobotocore (Amazon Bedrock)",
        rf"session\.(get_session|AioSession)\(\)\.create_client\({_BEDROCK_CALLS}",
    ),
    "vertexai": _library(
        "vertexai",
        rf"{_ANY}GenerativeModel(\.from_cached_content)?\(\)\.(generate_content|start_chat\(\)\.send_message)(_async)?|"
        rf"{_ANY}[A-Z]\w*Model(\.(from_pretrained|get_tuned_model))?\(\)\.(predict(_streaming)?(_async)?|"
        r"batch_predict|get_embeddings(_async)?|generate_images|edit_image|upscale_image|segment_image|get_captions|"
        r"ask_question|start_chat\(\)\.send_message(_streaming)?(_async)?)",
        rf"{_ANY}[A-Z]\w*Model(\.(from_pretrained|from_cached_content|get_tuned_model))?",
    ),
    "azure.ai.inference": _library(
        "azure-ai-inference",
        r"(aio\.)?(ChatCompletionsClient|EmbeddingsClient|ImageEmbeddingsClient|load_client)\(\)\.(complete|embed)",
        r"(aio\.)?(ChatCompletionsClient|EmbeddingsClient|ImageEmbeddingsClient|load_client)",
    ),
    "huggingface_hub": _library(
        "huggingface_hub",
        rf"{_ANY}(Async)?InferenceClient\(\)\.(chat\.completions\.create|chat_completion|post|text_(generation|"
        r"classification|to_\w+)|image_(classification|segmentation|to_\w+)|audio_(classification|to_audio)|"
        r"automatic_speech_recognition|feature_extraction|fill_mask|object_detection|(\w+_)?question_answering|"
        r"sentence_similarity|summarization|tabular_(classification|regression)|token_classification|translation|"
        rf"zero_shot_(image_)?classification)|{_ANY}InferenceApi\(\)",
        rf"{_ANY}((Async)?InferenceClient|InferenceApi)",
    ),
    "transformers": _library(
        "transformers",
        rf"{_ANY}(pipeline|[A-Z]\w*Pipeline)\(\)|{_ANY}[A-Z]\w*\.from_pretrained\(\)"
        r"(\.(to|cuda|cpu|eval|half|float|bfloat16)\(\))*\.(generate|generate_batch|chat)",
        rf"{_ANY}(pipeline|[A-Z]\w*Pipeline)|{_GENERATING_MODEL}",
    ),
    "agents": _library(
        "OpenAI Agents SDK",
        rf"{_ANY}(Runner(\(\))?\.(run|run_sync|run_streamed)|RealtimeRunner\(\)\.run|VoicePipeline\(\)\.run|"
        r"run_demo_loop)",
        rf"{_ANY}(Runner|RealtimeRunner|VoicePipeline|run_demo_loop)",
    ),
    "crewai": _library(
        "CrewAI",
        rf"{_ANY}(Crew\(\)\.(a?kickoff(_for_each)?|kickoff(_for_each)?_async|train|test|replay)|"
        r"(Agent|LiteAgent)\(\)\.(a?kickoff|kickoff_async|chat|a?execute_task)|LLM\(\)\.a?call|"
        r"Task\(\)\.(a?execute_sync|execute_async))",
        rf"{_ANY}(Crew|CrewBase|Agent|LiteAgent|LLM)",
    ),
    "autogen_agentchat": _library("AutoGen", rf"{_AGENTCHAT}\(\)\.{_RUNS_TEAM}", _AGENTCHAT),
    "autogen_ext": _library(
        "AutoGen",
        r"models\.(\w+\.)*(?!Replay)\w*(ChatCompletionClient|ChatCompletionCache)\(\)\.(create|create_stream)|"
        rf"(agents|teams)\.(\w+\.)*[A-Z]\w*(Agent|Surfer|MagenticOne)\(\)\.{_RUNS_TEAM}|"
        rf"teams\.(\w+\.)*MagenticOne\(\)\.{_RUNS_TEAM}",
        r"models\.(\w+\.)*(?!Replay)\w*ChatCompletionClient|"
        r"(agents|teams)\.(\w+\.)*([A-Z]\w*(Agent|Surfer)|MagenticOne)",
    ),
    "autogen_core": _library(
        "AutoGen",
        r"models\.ChatCompletionClient(\.load_component)?\(\)\.(create|create_stream)",
        r"models\.ChatCompletionClient\.load_component",
    ),
    "autogen": _library(
        "AutoGen",
        rf"{_ANY}(\w*(Agent|GroupChatManager)\(\)\.(a_)?(initiate_chats?|generate_(oai_)?reply|run(_iter)?)|"
        r"(a_)?(initiate_chats|initiate_group_chat|run_group_chat(_iter)?)|OpenAIWrapper\(\)\.create)",
        rf"{_ANY}(\w*(Assistant|Conversable)Agent|GroupChatManager|OpenAIWrapper)",
    ),
    "llama_index": _library(
        "LlamaIndex",
        rf"({_LLAMA_LLM}\(\)|core\.(settings\.)?Settings\.llm)(\.as_structured_llm\(\))?\.(a?(complete|chat|predict|"
        r"stream|structured_predict|predict_and_call|chat_with_tools)|a?stream_(complete|chat|structured_predict|"
        r"chat_with_tools))|"
        r"(embeddings\.(\w+\.)*[A-Z]\w*\(\)|core\.(settings\.)?Settings\.embed_model)\."
        r"a?get_(text|query|agg)_embedding\w*|"
        rf"{_ANY}{_LLAMA_INDEX}\.from_documents|"
        rf"({_ANY}[A-Z]\w*(Query|Chat)Engine(\.\w+)?\(\)|.*\.as_(query|chat)_engine\(\))\."
        r"(a?query|a?chat|a?stream_chat|(streaming_)?chat_repl)|"
        rf"{_ANY}{_LLAMA_AGENT}(\.\w+)?\(\)\.(run|a?chat|a?stream_chat|a?query)|"
        rf"{_ANY}get_response_synthesizer\(\)\.a?synthesize",
        rf"{_LLAMA_LLM}|{_ANY}({_LLAMA_INDEX}|{_LLAMA_AGENT}|[A-Z]\w*(Query|Chat)Engine)(\.from_\w+)?|"
        rf"{_ANY}(load_index_from_storage|get_response_synthesizer)",
    ),
    "pydantic_ai": _library(
        "Pydantic AI",
        rf"{_ANY}Agent(\.from_(spec|file))?\(\)\.(run(_sync|_stream|_stream_sync|_stream_events)?|iter|to_cli(_sync)?)|"
        r"direct\.model_request(_sync|_stream|_stream_sync|_batch)?|"
        rf"{_ANY}(Embedder\(\)\.embed(_query|_documents)?(_sync)?|ImageGenerator\(\)\.generate(_sync)?|"
        r"Transcriber\(\)\.transcribe(_sync)?)",
        rf"{_ANY}(Agent(\.from_(spec|file))?|Embedder|ImageGenerator|Transcriber)",
    ),
    "dspy": _library(
        "DSPy",
        rf"{_DSPY_MODULE}\(\)(\.(acall|forward|aforward|batch))?|{_ANY}(asyncify|streamify|syncify)\(\)",
        rf"{_DSPY_MODULE}|{_ANY}Module",
    ),
    "google.adk": _library(
        "Google ADK",
        rf"{_ANY}(Runner|InMemoryRunner)\(\)\.(run|run_async|run_live|run_debug)",
        # Google's own command starts an app that only defines its agent.
        rf"{_ANY}(Runner|InMemoryRunner|Agent|LlmAgent|ManagedAgent)",
    ),
    "claude_agent_sdk": _library(
        "Claude Agent SDK", rf"{_ANY}query|{_ANY}ClaudeSDKClient\(\)\.query", rf"{_ANY}(query|ClaudeSDKClient)",
    ),
    "semantic_kernel": _library(
        "Semantic Kernel",
        rf"{_ANY}({_KERNEL_SERVICE}(ClientBase)?\(\)|Kernel\(\)\.get_service\(\))\.(get_(streaming_)?(chat_message|"
        r"text|audio|image)_contents?|generate_(raw_)?embeddings|generate_image)|"
        rf"{_ANY}Kernel\(\)\.invoke_prompt(_stream)?|"
        rf"{_ANY}(\w+Agent(\.\w+)?|AgentRegistry\.create_from_\w+)\(\)\.(get_response|invoke|invoke_stream)|"
        rf"{_ANY}AgentGroupChat\(\)\.invoke(_stream)?(_single_turn)?|{_ANY}\w+Orchestration\(\)\.invoke",
        rf"{_ANY}({_KERNEL_SERVICE}|\w+Agent(\.(create|from)\w*)?|AgentRegistry\.create_from_\w+|AgentGroupChat|"
        r"\w+Orchestration)",
    ),
    "haystack": _library("Haystack", rf"{_HAYSTACK_MODEL}\(\)\.run(_async)?", _HAYSTACK_MODEL),
    "haystack_integrations": _library("Haystack", rf"{_HAYSTACK_MODEL}\(\)\.run(_async)?", _HAYSTACK_MODEL),
}
