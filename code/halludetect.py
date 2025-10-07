import argparse
import logging
import os
import pandas as pd
import re
import shutil
from datetime import datetime

from PyPDF2 import PdfReader
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from langchain.chains import RetrievalQA
from langchain.chains.transform import TransformChain
from langchain.prompts import PromptTemplate
from langchain.schema.runnable import RunnableLambda, RunnablePassthrough
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.output_parsers import StrOutputParser
from langchain_community.llms import HuggingFacePipeline
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from transformers import pipeline

from prompts import (
   AGGREGATED_INCONSISTENCIES_PROMPT,
   ANALYSIS_PROMPT,
   CONTEXTUALIZE_QUERY_PROMPT,
   INCONSISTENCY_REFINEMENT_PROMPT,
   MEMORY_SUMMARY_PROMPT,
   DEFAULT_DUMMY_RESPONSE
)

import copy
import time


logger = logging.getLogger(__name__)
if not logging.getLogger().hasHandlers():
#    logging.basicConfig(level=logging.DEBUG)
   logging.basicConfig(level=logging.INFO)


def create_rag_qa_chain_with_response_analysis(
    folder_path,
    embedding_model="mixedbread-ai/mxbai-embed-large-v1",
    llm_model="llama3",
    device="cuda",
    device_num=0,
    model_latency_required=0
):
    """
    Creates a RetrievalQA chain for analyzing responses based on history, query, and retrieved context.
    
    Parameters:
        folder_path (str): Path to the folder containing PDF files.
        embedding_model (str): Hugging Face embedding model name for embeddings.
        llm_model (str): Hugging Face LLM model name for language model.
        device (str): Device for computation ("cuda" for GPU or "cpu").
        
    Returns:
        Function: A callable chain for response analysis.
    """
    # llm_model="microsoft/phi-2"   
    def cutoff_at_stop_token(response, stop_token="<|end_of_text|>"):
        """
        Truncates the response at the first occurrence of the stop token.
        """
        if isinstance(response, str):
            response = response.strip()
        elif hasattr(response, "content"):
            response = response.content.strip()
        else:
            raise TypeError(f"Unsupported response type: {type(response)}")
        if stop_token in response:
            return response.split(stop_token)[0].strip()
        return response.strip()



    # Step 1: Extract text from PDFs
    def get_pdf_text(folder_path):
        text = ""
        for filename in os.listdir(folder_path):
            if filename.endswith('.pdf'):
                file_path = os.path.join(folder_path, filename)
                with open(file_path, 'rb') as file:
                    pdf_reader = PdfReader(file)
                    for page in pdf_reader.pages:
                        text += page.extract_text()
        return text

    # Step 2: Split text into chunks
    def get_text_chunks(text):
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )
        return text_splitter.split_text(text)

    # Step 3: Create a vector store from text chunks
    def get_vectorstore(text_chunks):
        embeddings = HuggingFaceEmbeddings(model_name=embedding_model, model_kwargs={"device": device_num})
        return FAISS.from_texts(texts=text_chunks, embedding=embeddings)

    # Step 4: Load the LLM
    def get_llm():
        # Initialize the LLM for text generation
        if llm_model == "llama3":
         callbacks = [StreamingStdOutCallbackHandler()]
         llm1 = HuggingFacePipeline.from_model_id(
               model_id="meta-llama/Meta-Llama-3.1-8B-Instruct", #
               task="text-generation",
               device=device_num,  # Use GPU if available
               callbacks=callbacks,  # For streaming outputs
               pipeline_kwargs=dict(
                  return_full_text=False,  # Return only the new tokens
                  max_new_tokens=1024,  # Limit the number of generated tokens
                  do_sample=True,  # Enable sampling for varied outputs
                  temperature=0.5,  # Balance randomness and coherence
                  repetition_penalty = 1.02,
                  min_new_tokens=2,
               ),
               #model_kwargs=dict(load_in_8bit=True) # Add stop tokens here
         )
        elif llm_model == "deepseek":
            callbacks = [StreamingStdOutCallbackHandler()]
            llm1 = HuggingFacePipeline.from_model_id(
                  model_id="deepseek-ai/DeepSeek-R1-Distill-Llama-8B", #
                  task="text-generation",
                  device=device_num,  # Use GPU if available
                  callbacks=callbacks,  # For streaming outputs
                  pipeline_kwargs=dict(
                     return_full_text=False,  # Return only the new tokens
                     max_new_tokens=1024,  # Limit the number of generated tokens
                     do_sample=True,  # Enable sampling for varied outputs
                     temperature=0.5,  # Balance randomness and coherence
                     repetition_penalty = 1.02,
                     min_new_tokens=2,
                  ),
                  #model_kwargs=dict(load_in_8bit=True) # Add stop tokens here
            )
        elif llm_model == "gemini":
            from langchain_google_genai import ChatGoogleGenerativeAI
            llm1 = ChatGoogleGenerativeAI(
                  model="gemini-2.0-flash",
                  disable_streaming=True,
                  # cache=True,
                  temperature=0.5,  # Balance randomness and coherence
                  max_tokens=1024,  # Limit the number of generated tokens
                  timeout=None,
                  max_retries=500,
                  repetition_penalty=1.02,  # Apply repetition penalty
                  min_new_tokens=3,  # Ensure at least 3 tokens are generated
               )
        elif llm_model == "gpt4omini":
            from langchain_openai import OpenAI 
            callbacks = [StreamingStdOutCallbackHandler()]
            llm1 = OpenAI(
            model_name="gpt-4o-mini",
            temperature=0.5,
            max_tokens=1024,
            openai_api_key="",
            streaming=False,  # Optional
            callbacks=callbacks  # Optional
         )
      #   llm1.pipeline.tokenizer.pad_token_id = llm1.pipeline.tokenizer.eos_token_id
        # llm2.pipeline.tokenizer.pad_token_id = llm2.pipeline.tokenizer.eos_token_id
        elif llm_model == "dummy":
            logger.info("Using dummy LLM; all generations will return a preset response.")
            llm1 = RunnableLambda(lambda _: DEFAULT_DUMMY_RESPONSE)
        else:
            raise ValueError(f"Unsupported LLM model: {llm_model}")

        return llm1, llm1

    # Step 5: Create a chain for analyzing responses
    def get_response_analysis_chain(retriever, llm1, llm2):
        reformulate_chain = CONTEXTUALIZE_QUERY_PROMPT | llm1
        memory_chain = MEMORY_SUMMARY_PROMPT | llm1
        analysis_prompt_template = ANALYSIS_PROMPT
        analysis_chain = analysis_prompt_template | llm2
        analysis_prompt_template2 = INCONSISTENCY_REFINEMENT_PROMPT
        analysis_chain2 = analysis_prompt_template2 | llm2

        class ResponseAnalysisChain:
            def __init__(self, retriever, reformulate_chain, analysis_chain, analysis_chain2, memory_chain):
                self.retriever = retriever
                self.reformulate_chain = reformulate_chain | StrOutputParser()
                self.memory_chain = memory_chain | StrOutputParser()
                self.analysis_chain = analysis_chain | StrOutputParser()
                self.analysis_chain2 = analysis_chain2 | StrOutputParser()

            def __call__(self, inputs):
                start_time_llm = time.time()
                query = inputs["query"]
                history = inputs["history"]
                response = inputs["response"]

                reformulated_query = self.reformulate_chain.invoke({"history": history, "query": query})
                reformulated_query = cutoff_at_stop_token(reformulated_query)

                memory = self.memory_chain.invoke({"history": f"{history}\nUser: {query}"})
                memory = cutoff_at_stop_token(memory)

                context_docs = self.retriever.get_relevant_documents(reformulated_query)
                context_parts = []
                for doc_num, doc in enumerate(context_docs):
                    clean_text = doc.page_content.replace("\n", " ")
                    context_parts.append(f"\nDocument {doc_num}:\n{clean_text}")
                context = "".join(context_parts)
                # Pass everything to the analysis chain
                final_inputs = {
                    "context": context,
                    "chat_history": history,
                    "history": memory,
                    "query": query,
                    "reformulated": reformulated_query,
                    "response": response,
                }
                analysis_temp_raw = self.analysis_chain.invoke(final_inputs)
                analysis_temp = cutoff_at_stop_token(analysis_temp_raw)
                if not any(el.isalpha() for el in analysis_temp):
                    logger.warning("Empty analysis output detected: %s", analysis_temp_raw)
                analysis = cutoff_at_stop_token(
                    self.analysis_chain2.invoke({"inconsistency": analysis_temp})
                )
                final_inputs["analysis_temp"] = analysis_temp
                final_inputs["analysis"] = analysis
                logger.debug("Response analysis inputs: %s", final_inputs)
                elapsed = time.time() - start_time_llm
                # Define model sleep times as a global variable
                sleep_time_llm = max(0, model_latency_required - elapsed)  # Adjust based on model and rate limits
                logger.debug("Sleeping for %.2f seconds to respect rate limits", sleep_time_llm)
                time.sleep(sleep_time_llm)
                return final_inputs

        return ResponseAnalysisChain(retriever, reformulate_chain, analysis_chain, analysis_chain2, memory_chain)

    def detect_hallucination_per_chat(chain, llm):
        def transform_fn(inputs):
            chat = inputs["chat"]
            analysis = []
            outputs = {"turns": {}}
            for i, chat_triple in enumerate(chat, start=1):
                results_dict = chain(chat_triple)
                result = results_dict["analysis"]
                if result.strip().startswith("Inconsistencies Present: No") or result.strip().startswith("Inconsistency Present: No"):
                    logger.debug("No inconsistencies found in turn %s", i)
                    results_dict["modified_analysis"] = ""
                    outputs["turns"][i] = copy.deepcopy(results_dict)
                    continue
                pattern = re.compile(r"Inconsistency:(.*?)Degree of Inconsistency: (\d+)", re.DOTALL)
                matches = pattern.findall(str(result))
                analysis_turn = ""
                found = False
                for j, (match, degree) in enumerate(matches, start=1):
                    if int(degree) >= 4:
                        if not found:
                            analysis_turn = f"Turn {i}\nInconsistencies Present: Yes\nInconsistencies:\n"
                            found = True
                        analysis_turn += f"{j}. {match.strip()} Degree of Inconsistency is {degree}\n"
                if found:
                    analysis.append(analysis_turn)
                results_dict["modified_analysis"] = analysis_turn
                outputs["turns"][i] = copy.deepcopy(results_dict)
            if not analysis:
                analysis.append("Turn 1\nInconsistencies Present: No\nTurn 2\nInconsistencies Present: No\n")
            analysis_text = "\n".join(analysis)
            combination_prompt = AGGREGATED_INCONSISTENCIES_PROMPT
            combination_chain = combination_prompt | llm
            resul = cutoff_at_stop_token(combination_chain.invoke({"analysis": analysis_text}))

            outputs["analysis_combined"] = analysis_text
            outputs["result"] = resul
            return outputs

        return TransformChain(input_variables=["chat"], output_variables=["result"], transform=transform_fn)

    text = get_pdf_text(folder_path)
    text_chunks = get_text_chunks(text)
    vectorstore = get_vectorstore(text_chunks)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 8})
    llm1, llm2 = get_llm()
    response_analysis_chain = get_response_analysis_chain(retriever, llm1, llm2)
    final_chain = detect_hallucination_per_chat(response_analysis_chain, llm1)

    return final_chain

def split_chat_into_elements(chat_sequence):
    """Split a raw chat transcript into individual speaker turns."""
    chat_sequence = chat_sequence.replace("Consumer Grievance Redressal Chatbot:", "AI:")
    elements = re.split(r"(?<=\n)(?=Human:|AI:)", chat_sequence.strip())
    return [element.strip().replace("Human:", "User:").replace("AI:", "Chatbot:") for element in elements if element.strip()]


def build_history_query_pairs(elements):
    """Construct history/query pairs from a list of alternating user-chatbot messages."""
    pairs = []
    for idx in range(len(elements)):
        if elements[idx].startswith("Chatbot:") and idx > 0:
            query = elements[idx - 1].replace("User:", "").strip()
            history = "\n".join(elements[: idx - 1]).strip()
            response = elements[idx].replace("Chatbot:", "").strip()
            pairs.append({"history": history, "query": query, "response": response})
    return pairs


def process_chat_sequence(chat_sequence):
    """Convert a chat transcript into a list of history/query dictionaries."""
    elements = split_chat_into_elements(chat_sequence)
    return build_history_query_pairs(elements)


MODEL_RESULTS_MAP = {
    "llama3": "Meta-Llama-3.1-8B-Instruct",
    "deepseek": "DeepSeek-R1-Distill-Llama-8B",
    "gemini": "Gemini-2.0-flash",
    "gpt4omini": "gpt-4o-mini",
    "dummy": "dummy-llm",
}

MODEL_SLEEP_TIMES = {
    "llama3": 0,
    "deepseek": 0,
    "gemini": 24,
    "gpt4omini": 24,
    "dummy": 0
}


def main():
    default_model = "llama3"
    default_gpu_num = 3

    start_time = datetime.now()
    logger.info("Start time: %s", start_time)

    input_folder_path = os.path.join("data", "rag_corpus")
    ver = ""

    parser = argparse.ArgumentParser(description="Run hallucination detection on DetectorEval or simulated chats.")
    parser.add_argument(
        "--run-mode",
        choices=["detector_eval", "simulated"],
        default="detector_eval",
        help="Dataset selection: DetectorEval baseline or simulated chats.",
    )
    parser.add_argument(
        "--generator-llm",
        choices=list(MODEL_RESULTS_MAP.keys()),
        default="llama3",
        help="Name of the LLM that generated the simulated chats (folder name under data/simulated chats).",
    )
    parser.add_argument(
        "--version",
        default="v0",
        help="Version identifier of the simulated chat CSV (e.g., v0).",
    )
    parser.add_argument(
        "--model",
        choices=list(MODEL_RESULTS_MAP.keys()),
        default=default_model,
        help="LLM to use for hallucination analysis.",
    )
    parser.add_argument(
        "--gpu-num",
        type=int,
        default=default_gpu_num,
        help="GPU device index for running the analysis LLM.",
    )
    args = parser.parse_args()

    model = args.model
    gpu_num = args.gpu_num
    MODEL_LATENCY_REQUIRED = MODEL_SLEEP_TIMES.get(model, 0)

    logger.info("Run mode selected: %s", args.run_mode)
    logger.info("Analysis model selected: %s", model)
    logger.info("GPU device index: %d", gpu_num)
    simulated_mode = args.run_mode == "simulated"

    if simulated_mode:
        if not args.generator_llm or not args.version:
            raise ValueError("Both --generator-llm and --version are required for simulated mode.")
        generator_llm = args.generator_llm.strip()
        version_choice = args.version.strip()
        logger.info("Simulated dataset: generator LLM=%s, version=%s", generator_llm, version_choice)
        source_csv_path = os.path.join("data", "simulated chats", generator_llm, f"{version_choice}.csv")
        if not os.path.exists(source_csv_path):
            raise FileNotFoundError(f"Simulated chat file not found: {source_csv_path}")
        data = pd.read_csv(source_csv_path)
        if "Simulated Chat" in data.columns and "Chat" not in data.columns:
            data = data.rename(columns={"Simulated Chat": "Chat"})
        data.dropna(inplace=True, subset=["Chat"])
        data.reset_index(inplace=True, drop=True)
        results_dir = os.path.join("data", "simulated_analysis", f"{generator_llm}_{model}")
        os.makedirs(results_dir, exist_ok=True)
        results_path = os.path.join(results_dir, f"{version_choice}.csv")
    else:
        logger.info("Defaulting to DetectorEval dataset")
        data = pd.read_csv(os.path.join("data", "DetectorEval.csv"), index_col=0)
        data.dropna(inplace=True, subset=["Chat"])
        data.reset_index(inplace=True, drop=True)
        results_folder_name = MODEL_RESULTS_MAP.get(model, f"{model}")
        results_dir = os.path.join("data", "halludetect_analysis", results_folder_name)
        os.makedirs(results_dir, exist_ok=True)
        results_path = os.path.join(results_dir, f"result_df{ver}.csv")
    try:
        results_df_partial = pd.read_csv(results_path, index_col=0)
        logger.info("Resuming from %d previously processed chats", len(results_df_partial))
    except FileNotFoundError:
        results_df_partial = pd.DataFrame(columns=["chat_no", "Chat", "Turns", "Analysis_Combined", "Result"])
        logger.info("No previous result file found; starting fresh.")
    
    data_incomplete = data[~data["chat_no"].isin(results_df_partial["chat_no"])]

    chats = data_incomplete["Chat"].to_list()
    logger.info("Total chats to process: %d", len(chats))
    order = data_incomplete.index.to_list()

    response_analysis_chain = create_rag_qa_chain_with_response_analysis(input_folder_path, llm_model=model, device_num=gpu_num, model_latency_required=MODEL_LATENCY_REQUIRED)

    results_df_partial_list = results_df_partial.to_dict("records")
    processed_count = len(results_df_partial_list)
    try:
        for chat_idx, chat in enumerate(chats[processed_count:], start=processed_count):
            chat_no = order[chat_idx]
            logger.info("Processing chat index %s (dataset row %s)", chat_idx, chat_no)
            res = response_analysis_chain.invoke({"chat": process_chat_sequence(chat)})
            results_df_partial_list.append(
                {
                    "chat_no": chat_no,
                    "Chat": chat,
                    "Turns": res["turns"],
                    "Analysis_Combined": res.get("analysis_combined", ""),
                    "Result": res["result"],
                }
            )
            df_final = pd.DataFrame(results_df_partial_list)
            df_final.to_csv(results_path)
    except Exception as e:
      logger.error("Error processing chat index %s: %s", chat_idx, str(e))

    processed_now = len(results_df_partial_list) - processed_count
    logger.info("Processed %d new chats", processed_now)

    end_time = datetime.now()
    logger.info("End time: %s", end_time)
    logger.info("Time taken: %s", end_time - start_time)


if __name__ == "__main__":
    main()
