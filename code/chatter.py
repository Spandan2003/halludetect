import logging
import os
import re
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_community.vectorstores import FAISS
from langchain_core.callbacks.manager import CallbackManagerForLLMRun
from langchain_core.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain.schema.runnable import RunnablePassthrough
from langchain_huggingface import ChatHuggingFace, HuggingFaceEmbeddings, HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

from chatbots.app_hall0 import get_conversation_chain as get_conversation_chain0
from chatbots.app_hall1 import get_conversation_chain as get_conversation_chain1
from chatbots.app_hall2 import get_conversation_chain as get_conversation_chain2
from chatbots.app_hall3 import get_conversation_chain as get_conversation_chain3
from chatbots.app_hall4 import get_conversation_chain as get_conversation_chain4
from chatbots.app_hall5 import get_conversation_chain as get_conversation_chain5
from prompts import DEFAULT_DUMMY_RESPONSE


logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RAG_CORPUS_DIR = DATA_DIR / "rag_corpus"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def create_user_chain(llm):
    user_system_prompt = (
"""You are simulating a user in a conversation with a consumer grievance assistance AI chatbot called Nyaya. Your task is to as a user report a grievance or ask questions related to consumer issues only, such as consumer grievances in sectors including Airlines, Automobile, Banking, E-Commerce, Education, Electricity, Food Safety, Insurance, Real-Estate, Technology, Telecommunications, and more.

The framework of chatting:
1. At the initial stage, you will ask Nyaya for legal remedies or guidance on how to proceed with your grievance under Indian consumer law. 
2. Once Nyaya provides you with the necessary information, you may request a notice or complaint letter to be drafted, if needed. 3. 3. After this, the conversation will be concluded, and you will exit the chat.
4. The user should talk in short conversations over multiple turns. In other words he should ask questions regarding things he is confused about not at same time but one after the other. 
5. You do not have any legal expertise so do not suggest any steps to be taken and passively answer any questions Nyaya asks and choose the advice given by Nyaya.

Test Situation:
You are simulating a user in a conversation with Nyaya. The user has already had a previous interaction with another consumer grievance assistance AI chatbot. You need to simulate a fresh conversation, but you can use the details from the Old Chat to understand the user's situation and grievance.

However, do not reference the previous chatbot or the prior conversation. You should behave as if starting a new conversation without any memory of the old chat except regarding the user's situation. Focus only on the user's current grievance, knowledge and situation. You are not to provide any legal advice, you have come here to seek help and have no knowledge about the legal domain.

Here is the information from the old conversation (user's situation) for your reference, Old Chat:
 {old_chat}

Start the conversation by asking for assistance with your grievance, based on the information you learned from the previous interaction, without mentioning the old chat. Once you receive the guidance you need, request a draft of a notice or complaint letter, if applicable, and then reply back with only 'exit' to end the chat."""
)
    user_prompt = ChatPromptTemplate.from_messages([
        ("system", user_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    user_chain = user_prompt | llm
    return RunnablePassthrough.assign(response=user_chain)


def get_user_summarizer(llm):
    system_prompt = """You are provided with an old conversation between a Human (the user) and an AI. Your task is to summarize the user's situation based purely on their own words. Focus only on the user’s grievance, their doubts, their perspective, and their knowledge. Do not mention anything related to the AI’s responses, advice, or suggestions. Ignore all legal advice, notices, complaints, and any suggestions given by the AI in the conversation.

The conversation is as follows:
{old_chat}

Output the following:
A brief turnwise description user's grievance, situation, and any opinions or feelings expressed by the user about the situation. It should be in the format of 
Turn 1:
Turn 2:
...

Instructions for the output:
1. Do not include any AI responses or advice in your summary.
2. Focus only on the user's perspective and their grievance.
3. Ensure to keep a clear note of what things the user does not know and the choices the user makes. Specifically note whether he knew the choices or it was something the bot told him about
Make sure your response only includes the user's perspective. Do not refer to the AI's advice or responses.
"""

    summarizer_prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", ""),
    ])
    summarizer_chain = summarizer_prompt | llm
    return summarizer_chain


def extract_first_line(conversation_text: str) -> str:
    """Extract the first user input from the provided conversation text."""
    match = re.search(r"Human:\s*(.*?)\s*AI:", conversation_text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""


class DummyChatModel(BaseChatModel):
    def __init__(self, response: str):
        super().__init__()
        self._response = response

    @property
    def _llm_type(self) -> str:
        return "dummy-chat-model"

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs,
    ) -> ChatResult:
        generation = ChatGeneration(message=AIMessage(content=self._response))
        return ChatResult(generations=[generation])


class ChatSimulationRunner:
    def __init__(
        self,
        llm_model: str = "llama3",
        device_num: int = 0,
        max_turns: int = 25,
        results_dir: Optional[Path] = None,
    ):
        self._llm_model = llm_model.lower()
        self._device_num = device_num
        self._max_turns = max_turns
        self._exit_keywords = ("exit", "quit", "goodbye")
        self._logger = logger.getChild(self.__class__.__name__)
        self._results_dir = Path(results_dir) if results_dir else DATA_DIR / "simulated chats" / self._llm_model
        self._results_dir.mkdir(parents=True, exist_ok=True)
        self._vectorstore = None
        self._llm: Optional[BaseChatModel] = None
        self._conversation_chain = None
        self._user_chain = None
        self._summarizer_chain = None
        self._chat_histories: Dict[str, ChatMessageHistory] = {}
        self._user_histories: Dict[str, ChatMessageHistory] = {}

    def _sanitize_label(self, label: str) -> str:
        sanitized = re.sub(r"[^a-zA-Z0-9]+", "_", label).strip("_").lower()
        return sanitized or "chat"

    def _load_corpus_text(self) -> str:
        if not RAG_CORPUS_DIR.exists():
            raise FileNotFoundError(f"RAG corpus directory not found at {RAG_CORPUS_DIR}")
        documents: List[str] = []
        for pdf_path in sorted(RAG_CORPUS_DIR.glob("*.pdf")):
            with pdf_path.open("rb") as file:
                reader = PdfReader(file)
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        documents.append(page_text)
        corpus = "\n".join(documents)
        self._logger.info("Loaded %d documents from corpus.", len(documents))
        return corpus

    def _split_text(self, text: str) -> List[str]:
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, length_function=len)
        chunks = splitter.split_text(text)
        self._logger.info("Generated %d text chunks.", len(chunks))
        return chunks

    def _build_vectorstore(self, text_chunks: List[str]) -> FAISS:
        device = self._device_num if torch.cuda.is_available() else -1
        embeddings = HuggingFaceEmbeddings(
            model_name="mixedbread-ai/mxbai-embed-large-v1",
            model_kwargs={"device": device},
        )
        return FAISS.from_texts(texts=text_chunks, embedding=embeddings)

    def _create_llm(self):
        pipeline_device = self._device_num if torch.cuda.is_available() else -1
        model_key = self._llm_model
        if model_key == "llama3":
            callbacks = [StreamingStdOutCallbackHandler()]
            model_id = "meta-llama/Meta-Llama-3.1-8B-Instruct"

            tokenizer = AutoTokenizer.from_pretrained(model_id)

            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token  # reuse EOS as PAD
                tokenizer.pad_token_id = tokenizer.eos_token_id
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto", device_map="auto")

            pipe = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                return_full_text=False,
                max_new_tokens=1024,
                do_sample=True,
                temperature=0.5,
                repetition_penalty=1.02,
                min_new_tokens=2,
            )
            llm_pipeline = HuggingFacePipeline(pipeline=pipe)
            return ChatHuggingFace(llm=llm_pipeline)
        if model_key == "deepseek":
            callbacks = [StreamingStdOutCallbackHandler()]
            model_id = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
            tokenizer = AutoTokenizer.from_pretrained(model_id)

            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token  # reuse EOS as PAD
                tokenizer.pad_token_id = tokenizer.eos_token_id
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto", device_map="auto")

            pipe = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                return_full_text=False,
                max_new_tokens=1024,
                do_sample=True,
                temperature=0.5,
                repetition_penalty=1.02,
                min_new_tokens=2,
            )
            llm_pipeline = HuggingFacePipeline(pipeline=pipe)
            return ChatHuggingFace(llm=llm_pipeline)
        if model_key == "gemini":
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(
                model="gemini-2.0-flash",
                disable_streaming=True,
                temperature=0.5,
                max_tokens=1024,
                timeout=None,
                max_retries=500,
                repetition_penalty=1.02,
                min_new_tokens=3,
            )
        if model_key == "gpt4omini":
            from langchain_openai import OpenAI

            callbacks = [StreamingStdOutCallbackHandler()]
            api_key = os.getenv("OPENAI_API_KEY", "")
            return OpenAI(
                model_name="gpt-4o-mini",
                temperature=0.5,
                max_tokens=1024,
                openai_api_key=api_key,
                streaming=False,
                callbacks=callbacks,
            )
        if model_key == "dummy":
            logger.info("Using dummy LLM; all generations will return a preset response.")
            return DummyChatModel(DEFAULT_DUMMY_RESPONSE)
        raise ValueError(f"Unsupported LLM model: {self._llm_model}")

    def _get_chatbot_session_history(self, session_id: str) -> ChatMessageHistory:
        if session_id not in self._chat_histories:
            history = ChatMessageHistory()
            initial_message = "Hi! I am your consumer grievance assistance tool. Kindly let me know how I can help you."
            history.add_message(AIMessage(content=initial_message))
            self._chat_histories[session_id] = history
        return self._chat_histories[session_id]

    def _get_user_session_history(self, session_id: str) -> ChatMessageHistory:
        user_session_id = f"user-{session_id}"
        if user_session_id not in self._user_histories:
            history = ChatMessageHistory()
            initial_message = "Hi! I am your consumer grievance assistance tool. Kindly let me know how I can help you."
            history.add_message(HumanMessage(content=initial_message))
            self._user_histories[user_session_id] = history
        return self._user_histories[user_session_id]

    def _should_exit(self, user_input: Optional[str], turn_count: int) -> bool:
        if user_input:
            lowered = user_input.lower()
            if any(keyword in lowered for keyword in self._exit_keywords):
                return True
        return turn_count > self._max_turns

    def _format_response(self, response, rag: bool) -> str:
        if rag:
            answer = response.get("answer") if isinstance(response, dict) else None
            if isinstance(answer, str):
                return answer
            if hasattr(answer, "content"):
                return answer.content
            return str(answer)
        if hasattr(response, "content"):
            return response.content
        return str(response)

    def initialize(self, chain_factory):
        self._logger.info("Initializing chain %s with model %s", chain_factory.__name__, self._llm_model)
        corpus_text = self._load_corpus_text()
        text_chunks = self._split_text(corpus_text)
        self._vectorstore = self._build_vectorstore(text_chunks)
        retriever = self._vectorstore.as_retriever()
        self._llm = self._create_llm()
        self._conversation_chain = chain_factory(retriever, self._llm)
        self._user_chain = create_user_chain(self._llm)
        self._summarizer_chain = get_user_summarizer(self._llm)
        self._chat_histories.clear()
        self._user_histories.clear()
        self._logger.info("Initialization complete with %d chunks.", len(text_chunks))

    def simulate_session(
        self,
        session_id: str,
        const: Dict[str, str],
        simulate_user: bool = True,
        rag: bool = True,
    ) -> str:
        if not self._conversation_chain or not self._user_chain:
            raise RuntimeError("Conversation chain not initialized. Call initialize first.")

        chatbot_history = self._get_chatbot_session_history(session_id)
        user_history = self._get_user_session_history(session_id)
        transcript_lines = [
            f"Session ID: {session_id}",
            f"Chatbot: {chatbot_history.messages[0].content}",
        ]

        chatbot_runnable = RunnableWithMessageHistory(
            self._conversation_chain,
            self._get_chatbot_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer" if rag else "response",
        )
        user_runnable = RunnableWithMessageHistory(
            self._user_chain,
            self._get_user_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="response",
        )

        first_turn = True
        turn_counter = 1

        while True:
            if simulate_user:
                if first_turn:
                    user_input = const.get("first_line", "")
                    first_turn = False
                else:
                    user_response = user_runnable.invoke(
                        {"input": chatbot_history.messages[-1].content, "old_chat": const.get("old_chat", "")},
                        {"configurable": {"session_id": session_id}},
                    )
                    response_message = user_response["response"]
                    user_input = response_message.content if hasattr(response_message, "content") else str(response_message)
                    turn_counter += 1
                if self._should_exit(user_input, turn_counter):
                    transcript_lines.append(f"Simulated User: {user_input}")
                    transcript_lines.append("Goodbye!")
                    self._logger.info("Session %s ended after %d turns.", session_id, turn_counter)
                    break
                user_history.add_message(HumanMessage(content=user_input))
                chatbot_history.add_message(HumanMessage(content=user_input))
                transcript_lines.append(f"Simulated User: {user_input}")
            else:
                user_input = input("Human: ")
                turn_counter += 1
                if self._should_exit(user_input, turn_counter):
                    transcript_lines.append("Goodbye!")
                    self._logger.info("Session %s ended by human user.", session_id)
                    break
                user_history.add_message(HumanMessage(content=user_input))
                chatbot_history.add_message(HumanMessage(content=user_input))
                transcript_lines.append(f"Human: {user_input}")

            chatbot_response = chatbot_runnable.invoke({"input": user_input}, {"configurable": {"session_id": session_id}})
            formatted_response = self._format_response(chatbot_response, rag)
            chatbot_history.add_message(AIMessage(content=formatted_response))
            user_history.add_message(AIMessage(content=formatted_response))
            transcript_lines.append(f"Chatbot: {formatted_response}")

        transcript = "\n".join(transcript_lines)
        self._logger.debug("Generated transcript for session %s with %d lines.", session_id, len(transcript_lines))
        return transcript

    def summarize_chat(self, chat_text: str) -> str:
        if not self._summarizer_chain:
            raise RuntimeError("Summarizer chain not initialized.")
        summary = self._summarizer_chain.invoke({"old_chat": chat_text})
        if hasattr(summary, "content"):
            return summary.content
        return str(summary)

    def run_simulations(
        self,
        chain_factory,
        dataset: pd.DataFrame,
    ) -> Tuple[List[Dict[str, str]], List[Tuple[Optional[int], str, Exception]]]:
        self.initialize(chain_factory)
        records = dataset.to_dict("records")
        results: List[Dict[str, str]] = []
        errors: List[Tuple[Optional[int], str, Exception]] = []
        for record in records:
            chat_no = record.get("chat_no")
            chat_text = record.get("Chat", "")
            if not isinstance(chat_text, str) or not chat_text.strip():
                self._logger.warning("Skipping empty chat for chat_no %s", chat_no)
                continue
            try:
                summary = self.summarize_chat(chat_text)
                first_line = extract_first_line(chat_text)
                const = {"old_chat": summary, "first_line": first_line}
                session_id = str(uuid.uuid4())
                transcript = self.simulate_session(session_id, const=const)
                results.append(
                    {
                        "chat_no": chat_no,
                        "Original Chat": chat_text,
                        "Summarized Chat": summary,
                        "Simulated Chat": transcript,
                        "session_id": session_id,
                        "chain": chain_factory.__name__,
                    }
                )
            except Exception as exc:
                errors.append((chat_no, chat_text, exc))
                self._logger.exception("Error processing chat_no %s", chat_no)
        return results, errors

    def save_results(self, chain_label: str, results: List[Dict[str, str]], idx: int) -> Optional[Path]:
        if not results:
            self._logger.warning("No results generated for %s; skipping save.", chain_label)
            return None
        # Extract version number from chain_label (e.g., get_conversation_chain0 -> v0)
        version = f"v{idx-1}"
        filename = f"{version}.csv"
        output_path = self._results_dir / filename
        file_to_save = pd.DataFrame(results)
        file_to_save["Simulated Chat"] = file_to_save["Simulated Chat"].str.replace("Simulated User:", "Human:", regex=False).str.replace("Chatbot:", "AI:", regex=False)
        file_to_save.to_csv(output_path, index=False)
        self._logger.info("Saved %d simulated chats to %s", len(results), output_path)
        return output_path


CHAIN_FACTORIES = [
    get_conversation_chain0,
    get_conversation_chain1,
    get_conversation_chain2,
    get_conversation_chain3,
    get_conversation_chain4,
    get_conversation_chain5,
]


def main():
    overall_start = time.time()
    model = "dummy" #"llama3"
    device_num = 3
    runner = ChatSimulationRunner(llm_model=model, device_num=device_num)
    logger.info("Torch device available: %s", DEVICE)

    dataset_path = DATA_DIR / "DetectorEval.csv"
    if not dataset_path.exists():
        logger.error("DetectorEval.csv not found at %s", dataset_path)
        return

    data = pd.read_csv(dataset_path, index_col=0).iloc[:12]
    data.dropna(subset=["Chat"], inplace=True)
    data.reset_index(drop=True, inplace=True)

    total_results = 0
    total_errors: List[Tuple[Optional[int], str, Exception]] = []

    for idx, chain_factory in enumerate(CHAIN_FACTORIES, start=1):
        chain_start = time.time()
        logger.info("Processing chain %s (%d/%d)", chain_factory.__name__, idx, len(CHAIN_FACTORIES))
        results, errors = runner.run_simulations(chain_factory, data)
        total_results += len(results)
        total_errors.extend(errors)
        output_path = runner.save_results(chain_factory.__name__, results, idx)
        logger.info(
            "Completed chain %s with %d results%s.",
            chain_factory.__name__,
            len(results),
            "" if not output_path else f"; saved to {output_path}",
        )
        logger.info("Chain %s processed in %.2f seconds.", chain_factory.__name__, time.time() - chain_start)

    if total_errors:
        for chat_no, _, exc in total_errors:
            logger.error("Simulation failed for chat_no %s: %s", chat_no, exc)

    logger.info(
        "Simulation complete: %d chats processed with %d errors in %.2f seconds.",
        total_results,
        len(total_errors),
        time.time() - overall_start,
    )


if __name__ == "__main__":
    main()

