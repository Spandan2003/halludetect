import logging
import re
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, Iterable, Tuple

import pandas as pd
import torch
from PyPDF2 import PdfReader
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.schema.runnable import RunnablePassthrough
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_community.llms import HuggingFacePipeline
from langchain_community.vectorstores import FAISS
from langchain_core.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import ChatHuggingFace, HuggingFaceEmbeddings

from prompts import DEFAULT_DUMMY_RESPONSE

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)


DEVICE_LABEL = "cuda" if torch.cuda.is_available() else "cpu"
DATA_ROOT = Path("data")
CORPUS_DIR = DATA_ROOT / "rag_corpus"
DEFAULT_MODEL = "llama3"
DEFAULT_DEVICE_NUM = 0
EMBEDDING_MODEL = "mixedbread-ai/mxbai-embed-large-v1"


class DummyChatModel(BaseChatModel):
    """Minimal chat model returning a constant response for deterministic simulations."""

    def __init__(self, response: str = DEFAULT_DUMMY_RESPONSE):
        super().__init__()
        self._response = response

    @property
    def _llm_type(self) -> str:
        return "dummy"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        message = AIMessage(content=self._response)
        return ChatResult(generations=[ChatGeneration(message=message)])

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


_HF_PIPELINE_DEFAULTS = {
    "return_full_text": False,
    "max_new_tokens": 1024,
    "do_sample": True,
    "temperature": 0.5,
    "repetition_penalty": 1.02,
    "min_new_tokens": 2,
}


LLM_REGISTRY: Dict[str, Dict] = {
    "llama3": {
        "type": "huggingface",
        "model_id": "meta-llama/Meta-Llama-3.1-8B-Instruct",
        "pipeline_kwargs": _HF_PIPELINE_DEFAULTS,
    },
    "deepseek": {
        "type": "huggingface",
        "model_id": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        "pipeline_kwargs": _HF_PIPELINE_DEFAULTS,
    },
    "gemini": {
        "type": "google",
        "model_kwargs": {
            "model": "gemini-2.0-flash",
            "temperature": 0.5,
            "max_output_tokens": 1024,
            "top_p": 0.95,
            "top_k": 40,
            "max_retries": 5,
        },
    },
    "gpt4omini": {
        "type": "openai",
        "model_kwargs": {
            "model": "gpt-4o-mini",
            "temperature": 0.5,
            "max_tokens": 1024,
            "streaming": False,
        },
    },
    "dummy": {
        "type": "dummy",
    },
}


def list_available_models() -> Tuple[str, ...]:
    return tuple(LLM_REGISTRY.keys())


def load_pdf_corpus(folder_path: Path) -> str:
    corpus = []
    for file_path in sorted(folder_path.glob("*.pdf")):
        with open(file_path, "rb") as handle:
            reader = PdfReader(handle)
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    corpus.append(text)
    return "\n".join(corpus)


def create_text_chunks(text: str) -> Iterable[str]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, length_function=len)
    return splitter.split_text(text)


def create_vectorstore(chunks: Iterable[str]) -> FAISS:
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL, model_kwargs={"device": DEVICE_LABEL})
    return FAISS.from_texts(texts=list(chunks), embedding=embeddings)


def _build_huggingface_chat(model_id: str, device_num: int, pipeline_kwargs: Dict) -> ChatHuggingFace:
    callbacks = [StreamingStdOutCallbackHandler()]
    llm = HuggingFacePipeline.from_model_id(
        model_id=model_id,
        task="text-generation",
        device=device_num,
        callbacks=callbacks,
        pipeline_kwargs=pipeline_kwargs,
    )
    if hasattr(llm.pipeline, "tokenizer"):
        llm.pipeline.tokenizer.pad_token_id = llm.pipeline.tokenizer.eos_token_id
    return ChatHuggingFace(llm=llm)


def _build_gemini_chat(model_kwargs: Dict) -> BaseChatModel:
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError as exc:
        raise ImportError("langchain_google_genai must be installed to use the Gemini model.") from exc
    return ChatGoogleGenerativeAI(**model_kwargs)


def _build_openai_chat(model_kwargs: Dict) -> BaseChatModel:
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise ImportError("langchain-openai must be installed to use OpenAI chat models.") from exc
    return ChatOpenAI(**model_kwargs)


def load_chat_llm(model_name: str, device_num: int = DEFAULT_DEVICE_NUM, dummy_response: str = DEFAULT_DUMMY_RESPONSE) -> BaseChatModel:
    model_name = model_name.lower()
    if model_name not in LLM_REGISTRY:
        raise ValueError(f"Unsupported model '{model_name}'. Available options: {list_available_models()}")

    config = LLM_REGISTRY[model_name]
    model_type = config["type"]

    if model_type == "huggingface":
        pipeline_kwargs = dict(config.get("pipeline_kwargs", {}))
        return _build_huggingface_chat(config["model_id"], device_num, pipeline_kwargs)
    if model_type == "google":
        return _build_gemini_chat(dict(config.get("model_kwargs", {})))
    if model_type == "openai":
        return _build_openai_chat(dict(config.get("model_kwargs", {})))
    if model_type == "dummy":
        return DummyChatModel(response=dummy_response)

    raise ValueError(f"Unsupported LLM type '{model_type}' for model '{model_name}'.")


def build_user_chain(llm: BaseChatModel) -> RunnablePassthrough:
    user_system_prompt = """You are simulating a user in a conversation with a consumer grievance assistance AI chatbot called Nyaya.\nYour task is to report a consumer grievance and ask clarifying questions under Indian consumer law.\nKeep responses concise, escalate one point at a time, and ask Nyaya for remedies or next steps.\nDo not offer legal advice yourself. If Nyaya resolves the issue, request a draft notice if relevant, then reply with 'exit'.\nOld Chat context (for your reference only): {old_chat}"""

    user_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", user_system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    simulated_user = user_prompt | llm
    return RunnablePassthrough.assign(response=simulated_user)


vectorstore: FAISS | None = None
conversation_chain = None
user_chain = None
llm: BaseChatModel | None = None
chat_histories: Dict[str, ChatMessageHistory] = {}


def initialize(
    conversation_chain_factory: Callable,
    model_name: str = DEFAULT_MODEL,
    device_num: int = DEFAULT_DEVICE_NUM,
    corpus_dir: Path = CORPUS_DIR,
    dummy_response: str = DEFAULT_DUMMY_RESPONSE,
) -> Tuple:
    global vectorstore, conversation_chain, user_chain, llm

    logger.info("Initializing chatter with model '%s'", model_name)
    corpus_text = load_pdf_corpus(corpus_dir)
    if not corpus_text:
        raise ValueError(f"No PDF text found under {corpus_dir}.")

    chunks = create_text_chunks(corpus_text)
    vectorstore = create_vectorstore(chunks)
    retriever = vectorstore.as_retriever()
    llm = load_chat_llm(model_name, device_num=device_num, dummy_response=dummy_response)
    conversation_chain = conversation_chain_factory(retriever, llm)
    user_chain = build_user_chain(llm)

    logger.info("Initialization complete: model=%s, device=%s", model_name, DEVICE_LABEL)
    return conversation_chain, user_chain, llm


def get_session_history(store: Dict[str, ChatMessageHistory], session_id: str, initial_message: str) -> ChatMessageHistory:
    if session_id not in store:
        history = ChatMessageHistory()
        history.add_message(AIMessage(content=initial_message))
        store[session_id] = history
    return store[session_id]


def get_chatbot_session_history(session_id: str) -> ChatMessageHistory:
    initial = "Hi! I am your consumer grievance assistance tool. Kindly let me know how I can help you."
    return get_session_history(chat_histories, f"bot-{session_id}", initial)


def get_user_session_history(session_id: str) -> ChatMessageHistory:
    initial = "Hi! I am your consumer grievance assistance tool. Kindly let me know how I can help you."
    return get_session_history(chat_histories, f"user-{session_id}", initial)


def chat_handler(
    chatbot_chain,
    simulated_user_chain,
    session_id: str,
    simulate_user: bool = False,
    rag: bool = True,
    context: Dict[str, str] | None = None,
    max_turns: int = 25,
) -> str:
    if context is None:
        context = {"old_chat": "", "first_line": ""}

    chatbot_history = get_chatbot_session_history(session_id)
    user_history = get_user_session_history(session_id)

    transcript_lines = [f"Session ID: {session_id}", f"Chatbot: {chatbot_history.messages[0].content}"]
    print(transcript_lines[-1])

    chatbot_runnable = RunnableWithMessageHistory(
        chatbot_chain,
        get_chatbot_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer" if rag else "response",
    )
    user_runnable = RunnableWithMessageHistory(
        simulated_user_chain,
        get_user_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="response",
    )

    first_turn = True
    turns_completed = 0

    while True:
        if simulate_user:
            if first_turn and context.get("first_line"):
                user_input = context["first_line"]
            else:
                payload = {"input": chatbot_history.messages[-1].content, "old_chat": context.get("old_chat", "")}
                user_output = user_runnable.invoke(payload, {"configurable": {"session_id": session_id}})
                user_input = user_output["response"].content
            first_turn = False
            turns_completed += 1
            if user_input.lower().strip() == "exit" or turns_completed >= max_turns:
                print(user_input)
                transcript_lines.append(user_input)
                transcript_lines.append("Goodbye!")
                print("Goodbye!")
                break
            print(f"Simulated User: {user_input}")
            transcript_lines.append(f"Simulated User: {user_input}")
            user_history.add_message(HumanMessage(content=user_input))
        else:
            user_input = input("Human: ")
            if user_input.lower() in {"exit", "quit", "goodbye"}:
                print("Goodbye!")
                transcript_lines.append("Goodbye!")
                break
            user_history.add_message(HumanMessage(content=user_input))

        chatbot_history.add_message(HumanMessage(content=user_input))
        chatbot_response = chatbot_runnable.invoke({"input": user_input}, {"configurable": {"session_id": session_id}})
        formatted_response = (
            chatbot_response["answer"].replace("\n", "\n")
            if rag
            else chatbot_response.content.replace("\n", "\n")
        )
        chatbot_history.add_message(AIMessage(content=formatted_response))
        user_history.add_message(AIMessage(content=formatted_response))

        print(f"Chatbot: {formatted_response}")
        transcript_lines.append(f"Chatbot: {formatted_response}")

    return "\n".join(transcript_lines)


def extract_first_line(conversation_text: str) -> str:
    match = re.search(r"Human:\s*(.*?)\s*AI:", conversation_text, re.DOTALL)
    return match.group(1).strip() if match else ""


def build_user_summarizer(llm: BaseChatModel):
    system_prompt = (
        "You are provided with an old conversation between a Human and an AI. "
        "Summarize only the human's grievance, questions, and mindset turn-wise. "
        "Ignore the AI's advice or instructions. Always end with <|end_of_text|>. Old chat: {old_chat}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", ""),
    ])
    return prompt | llm | StrOutputParser()


def run_simulation(
    data_path: Path,
    conversation_chain_factory: Callable,
    model_name: str = DEFAULT_MODEL,
    device_num: int = DEFAULT_DEVICE_NUM,
    dummy_response: str = DEFAULT_DUMMY_RESPONSE,
    max_chats: int | None = None,
) -> None:
    initialize(conversation_chain_factory, model_name=model_name, device_num=device_num, dummy_response=dummy_response)
    summarizer_chain = build_user_summarizer(llm)

    df = pd.read_csv(data_path)
    chats = df["Chat"].tolist()
    if max_chats is not None:
        chats = chats[:max_chats]

    results = []
    errors = []

    for idx, chat in enumerate(chats):
        logger.info("Starting simulation %s/%s", idx + 1, len(chats))
        session_id = str(uuid.uuid4())

        try:
            chat_summary = summarizer_chain.invoke({"old_chat": chat})
            first_line = extract_first_line(chat)
            transcript = chat_handler(
                conversation_chain,
                user_chain,
                session_id,
                simulate_user=True,
                rag=True,
                context={"old_chat": chat_summary, "first_line": first_line},
            )
            results.append({
                "Original Chat": chat,
                "Summarized Chat": chat_summary,
                "Simulated Chat": transcript,
            })
        except Exception as exc:
            logger.exception("Error during simulation %s", idx)
            errors.append((idx, exc))
            continue

    if results:
        results_df = pd.DataFrame(results)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = DATA_ROOT / "simulated_chats" / model_name
        output_dir.mkdir(parents=True, exist_ok=True)
        results_file = output_dir / f"simulated_chats_{timestamp}.csv"
        results_df.to_csv(results_file, index=False)
        logger.info("Saved simulated chats to %s", results_file)

    if errors:
        logger.warning("Encountered %d errors during simulation", len(errors))
        for idx, exc in errors:
            logger.warning("Chat %s failed due to %s", idx, exc)


if __name__ == "__main__":
    from chatbots.app_hall0 import get_conversation_chain as get_conversation_chain0
    from chatbots.app_hall1 import get_conversation_chain as get_conversation_chain1
    from chatbots.app_hall2 import get_conversation_chain as get_conversation_chain2
    from chatbots.app_hall3 import get_conversation_chain as get_conversation_chain3
    from chatbots.app_hall4 import get_conversation_chain as get_conversation_chain4
    from chatbots.app_hall5 import get_conversation_chain as get_conversation_chain5

    chain_factories = [
        get_conversation_chain0,
        get_conversation_chain1,
        get_conversation_chain2,
        get_conversation_chain3,
        get_conversation_chain4,
        get_conversation_chain5,
    ]

    data_file = DATA_ROOT / "DetectorEval.csv"

    start = time.time()
    for factory in chain_factories:
        logger.info("Running simulations for %s", factory.__name__)
        try:
            run_simulation(
                data_path=data_file,
                conversation_chain_factory=factory,
                model_name=DEFAULT_MODEL,
                device_num=DEFAULT_DEVICE_NUM,
                max_chats=1,
            )
        except Exception as exc:
            logger.exception("Simulation failed for %s", factory.__name__)
    elapsed = time.time() - start
    logger.info("Simulation run completed in %.2f seconds", elapsed)

