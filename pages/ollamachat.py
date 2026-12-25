import streamlit as st
import functions
import requests
import os
from datetime import datetime
import json
from pathlib import Path

st.title("💬 Chat with your Ollama LLM")

ss = st.session_state # alias for convenience

prompt_names = list(ss.prompts_dict.keys())

def chat_json_path(chat_name):
    """Return a safe JSON filename for a chat."""
    safe_name = Path(chat_name).name  # prevent names containing directory paths
    return os.path.join(ss.paths["CHAT_FOLDER"], f"{safe_name}.json")


# =========================================================
# OLLAMA
# =========================================================

CONTEXT_LENGTHS = {
    "1K": 1_024,
    "2K": 2_048,
    "4K": 4_096,
    "8K": 8_192,
    "16K": 16_384,
    "24K": 24_576,
    "32K": 32_768,
    "48K": 49_152,
    "64K": 65_536,
    "80K": 81_920,
    "96K": 98_304,
    "112K": 114_688,
    "128K": 131_072,
}


with st.expander("Ollama settings", expanded=False, icon="🦙"):
    st.caption(
    "Make sure Ollama is running before starting a chat.\n\n"
    "If Ollama is not running, you can start it from here.\n\n"
    "If you start Ollama from this app, you can stop it from here as well.\n\n"
    "If Ollama is running outside this app, you can stop it only from outside the app.")

    # OLLAMA_HOST = "http://127.0.0.1:11434"
    OLLAMA_HOST = st.text_input("Ollama main URL", value="http://127.0.0.1:11434")
    # share Ollama host with all other pages
    ss.ollama_host = OLLAMA_HOST  

    # initialize models list
    models = []

    # Determine current state
    process = ss.ollama_process

    # Did our subprocess die?
    if process is not None and process.poll() is not None:
        # functions.add_log("--- Ollama process not running ---") 
        ss.ollama_process = None
        ss.ollama_started_by_app = False
        process = None

    selected_context_name = st.selectbox(
        "Context length",
        options=list(CONTEXT_LENGTHS.keys()),
        index=list(CONTEXT_LENGTHS.values()).index(ss.context_length),
        disabled=ss.ollama_process != None,
    )

    selected_context = CONTEXT_LENGTHS[selected_context_name]
    st.caption(f"Ollama context: `{selected_context:,}` tokens")
    # share ollama context lenght with other pages of the app

    ollama_running = functions.ollama_is_running(OLLAMA_HOST=OLLAMA_HOST, verbose=False)
    if ollama_running:
        if ss.ollama_started_by_app:
            st.success("Ollama is running (started by this app)")
            # functions.add_log("--- Ollama process running and started via this app ---") 
        else:
            st.success("Ollama is running")
            # functions.add_log("--- Ollama process running but not started via this app ---") 
            st.warning("if you want to stop Ollama, do it from outside the app. use BASH command: sudo killall -s 9 ollama")
                    
        # Add Ollama Models
        try:
            response = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=2)
            if response.status_code == 200:
                data = response.json()
                for m in data.get("models", []):
                    models.append(m["name"])
                # share models with all pages of the app
                ss.ollama_models = models
                # functions.add_log("--- Ollama models fetched successfully ---") 
        except Exception as e:
            st.warning(f"Error fetching Ollama models: {e}")
            # functions.add_log("--- Error fetching Ollama models ---") 
            pass # fail if Ollama is not running
    else:
        st.warning("Ollama is not running. Please start Ollama first.")
        # functions.add_log("--- Ollama is not running ---") 

        if st.button("▶ Start Ollama", width="stretch", key="start_ollama"):
            # functions.add_log("--- Start Ollama button clicked ---") 
            try:
                process = functions.start_ollama(
                    OLLAMA_HOST=OLLAMA_HOST,
                    OLLAMA_CONTEXT_LENGTH=selected_context)
                
                ss.ollama_process = process
                ss.ollama_started_by_app = True
                ss.context_length = selected_context
                st.success(f"Started Ollama with {selected_context:,} token context.")

                st.rerun()
            except Exception as e:
                st.error(f"Failed to start Ollama: {e}")
                # functions.add_log("--- Failed to start Ollama ---") 

    # Stop button
    if ss.ollama_started_by_app:
        if st.button("⏹ Stop Ollama", width="stretch", key="stop_ollama"):
            try:
                functions.stop_ollama(OLLAMA_HOST, ss.ollama_process)
            except Exception as e:
                st.warning(f"failed to stop Ollama with error: {e}")
                # functions.add_log("--- Failed to stop Ollama ---") 
            finally:
                ss.ollama_process = None
                ss.ollama_started_by_app = False
                # functions.add_log("--- Ollama process stopped ---")

                st.rerun()


# ---------------------------------------------------------
# Chat settings
# ---------------------------------------------------------

with st.expander("CHAT model settings", expanded=False, icon="🧠"):
    st.caption("Configure the chat model and other parameters before starting a conversation.\n\n"
               "Start Ollama first, then select a model and configure the parameters.\n\n")

    # model selection
    text_idx = ss.ollama_models.index("granite4.2:3b") if "granite4.2:3b" in ss.ollama_models else 0
    MODEL = st.selectbox("Main Model", ss.ollama_models, index=text_idx, key="Ollama chat model")

    st.subheader("Load a saved chat")
    # Only offer chats that have a matching JSON file.
    saved_chat_files = sorted(Path(ss.paths["CHAT_FOLDER"]).glob("*.json"))

    if saved_chat_files:
        selected_chat = st.selectbox(
            "Saved chats",
            options=saved_chat_files,
            format_func=lambda path: path.stem,
            key="saved_chat_selector",
        )

        if st.button("Load Chat", key="load_chat_button"):
            # functions.add_log("--- Load chat button clicked ---") 
            try:
                with open(selected_chat, "r", encoding="utf-8") as f:
                    chat_data = json.load(f)

                # Basic validation prevents malformed files from breaking the app.
                messages = chat_data.get("messages", [])
                if not isinstance(messages, list):
                    raise ValueError("The chat file does not contain a message list.")

                ss.chat_messages = messages
                ss.chat_system_prompt = chat_data.get("system_prompt", "")
                ss.chat_model = chat_data.get("model", MODEL)

                started_at = chat_data.get("started_at")
                ss.chat_started_at = (
                    datetime.fromisoformat(started_at) if started_at else datetime.now()
                )

                # Mark the chat as active if your app uses this flag.
                ss.chat_active = True
                # functions.add_log("--- Chat loaded successfully ---") 
                st.rerun()

            except (OSError, json.JSONDecodeError, ValueError) as e:
                st.error(f"Could not load that chat: {e}")
                # functions.add_log("--- Load chat button failed ---") 
    else:
        st.caption("No reloadable chats found.")

    with st.expander("Chat advanced settings", expanded=False, icon="⚙️"):
        
        # Ollama's local HTTP API.
        OLLAMA_URL = st.text_input("CHAT Ollama URL", value=f"{OLLAMA_HOST}/api/chat")

        # Generation temperature.
        # CHAT should generally be deterministic, so 0 is appropriate.
        TEMPERATURE = st.number_input("CHAT Temperature", 0.0, 3.0, 0.6, 0.1, help="Higher values make output more random. For CHAT, 0 is recommended for deterministic output.")

        # Maximum number of generated tokens.
        MAX_TOKENS = st.number_input("CHAT Max Tokens", -1, 100000, 10000, 1, help="Maximum number of tokens to generate. -1 = no limit.")

        # HTTP timeout.
        REQUEST_TIMEOUT = st.number_input("CHAT Request Timeout", 1, 1000, 300, 1, help="Timeout for CHAT requests in seconds.")

        STREAMING = st.toggle("Streaming Generation", value=True, key="chat_streaming", help="Whether to stream the model's output as it generates. If disabled, the model will return the full response at once.")

        TOP_P = st.number_input("Top-p", 0.0, 1.0, 0.9, 0.01, help="Top-p sampling for CHAT generation. Lower values = more focused output.")
        TOP_K = st.number_input("Top-k", 1, 1000, 50, 1, help="Top-k sampling for CHAT generation. Lower values = more focused output.")

    # path to save the chat
    CHAT_NAME = st.text_input(
        "Name the chat (without extension) before saving it!", 
        value=f"{ss.chat_started_at}_with_{MODEL}", 
        help=f"by default, chats will be stored as .md files in {ss.paths["CHAT_FOLDER"]}")


with st.expander("System prompt", expanded=True, icon="📝"):
    st.caption(
        "This is the system prompt that will be sent to the model at the start of the chat session.\n\n"
        "You can select a different prompt from the dropdown.\n\n"
        "You cannot change the system prompt during a chat session. To change it, start a new chat.\n\n")

    default_index = (
        prompt_names.index("CHAT_PROMPT")
        if "CHAT_PROMPT" in prompt_names else 0)

    prompt_name = st.selectbox(
        "Active Prompt",
        options=prompt_names,
        index=default_index,
        key="chat_prompt_selector"
    )

    chat_prompt_text = ss.prompts_dict.get(prompt_name,"")
    # show the prompt (editable) in a text area
    prompt_text = st.text_area(f"{prompt_name}", value=chat_prompt_text, key=f"edit_{prompt_name}", height="content")
    
    if st.button("Save modified prompt", key=f"save_{prompt_name}", width="stretch", disabled=ss.chat_messages != [], help="Save the modified prompt to the prompts.json file."):
        functions.save_prompt(ss.paths["PROMPTS_FILE"], prompt_name, prompt_text)


# with st.sidebar:


# =========================================================
# CHAT SESSION RENDERING    
# =========================================================

if ss.chat_start:
    # don't re-enter
    ss.chat_start = False

    # Delete any previous conversation from memory.
    ss.chat_messages = []

    # Record when this conversation started.
    ss.chat_started_at = datetime.now()

    # IMPORTANT:
    # Snapshot the prompt selected at the moment the chat is started.
    ss.chat_system_prompt = chat_prompt_text

    # Also remember the selected model.
    ss.chat_model = MODEL

    # functions.add_log(f"chat started with model: {MODEL}")
    st.rerun()

# =========================================================
# MAIN CHAT
# =========================================================

# Display previous messages, including both user and assistant messages
for message in ss.chat_messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            thinking = message.get("thinking", "")
            if thinking:
                with st.expander("🧠 Reasoning", expanded=False):
                    st.markdown(thinking)

        st.markdown(message.get("content", ""))


# Chat input
user_prompt = st.chat_input(
    f"Message {MODEL}...", 
    submit_mode="stop", 
    disabled=not ss.chat_active,
    #accept_file="multiple",
    #file_type=[".md", ".txt"],
    )
if user_prompt:
    # Store the user's message
    user_message = {
        "role": "user",
        "content": user_prompt,
    }

    ss.chat_messages.append(user_message)

    # Immediately show the user's message.
    with st.chat_message("user"):
        st.markdown(user_prompt)

    # Build the messages sent to Ollama
    ollama_messages = [
        {
            "role": "system",
            "content": ss.chat_system_prompt
        }    
    ]

    # # Add the actual conversation
    for message in ss.chat_messages:
        ollama_messages.append(
            {
                "role": message["role"],
                "content": message["content"],
            }
        )

    # Prepare assistant UI
    with st.chat_message("assistant"):
        # Reasoning display
        thinking_container = st.expander("🧠 Reasoning", expanded=False)
        with thinking_container:
            thinking_placeholder = st.empty()

        # Answer display
        answer_placeholder = st.empty()

        # Accumulators
        thinking_text = ""
        answer_text = ""

        try: # Stream Ollama
            for event in functions.stream_ollama_chat(
                messages=ollama_messages,
                ollama_url=OLLAMA_URL,
                model=MODEL,
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
                timeout=REQUEST_TIMEOUT,
                top_p=TOP_P,
                top_k=TOP_K,
                thinking=True, # Enable Ollama thinking.
                ):

                event_type = event["type"]
                chunk = event.get("content", "")

                # THINKING
                if event_type == "thinking":
                    thinking_text += chunk

                    # Update the reasoning area.
                    thinking_placeholder.markdown(thinking_text)

                # FINAL ANSWER
                elif event_type == "content":
                    answer_text += chunk

                    if STREAMING:
                        answer_placeholder.markdown(answer_text+ "▌")

                elif event_type == "done":
                    break

            # Render final answer
            answer_placeholder.markdown(answer_text)

            # Store complete assistant message
            assistant_message = {
                "role": "assistant",
                "content": answer_text,
                "thinking": thinking_text,
            }

            ss.chat_messages.append(assistant_message)

        except requests.exceptions.Timeout:
            error_message = ("⚠️ The request to Ollama timed out.")
            answer_placeholder.error(error_message)
            # functions.add_log("--- Request to Ollama timed out ---") 

        except requests.exceptions.RequestException as e:
            error_message = (f"⚠️ Could not connect to Ollama.\n\n '{e}'")
            answer_placeholder.error(error_message)
            # functions.add_log("--- Could not connect to Ollama ---")

        except Exception as e:
            error_message = (f"⚠️ Ollama returned an error.\n\n'{e}'")
            answer_placeholder.error(error_message)
            # functions.add_log("--- Ollama returned an error ---") 

    st.rerun()

# add buttons to stop chatting or save the chat
col1, col2 = st.columns(2)
with col1:
    new_chat = st.button(
        "Start New Chat",
        width="stretch",
        icon="🗯️",
        help="this button will reload the page and delete all messages," \
        "SAVE your chat first, or you'll lose these messages!")
with col2:
    save_chat = st.button(
        "Save Chat",
        width="stretch",
        icon="💾",
        help="remember to give an appropriate name to the chat!")
    
if new_chat:
    # functions.add_log("--- New chat button clicked ---")
    ss.chat_start = True
    ss.chat_active = True
    ss.chat_messages = []
    ss.chat_started_at = None
    st.rerun()

if save_chat:
    # functions.add_log("--- Save chat button clicked ---") 
    if not ss.chat_active:
        st.warning("There is no active chat to save.")
    elif not ss.chat_messages:
        st.warning("The current chat is empty.")
    else:
        os.makedirs(ss.paths["CHAT_FOLDER"], exist_ok=True)
        chat_filepath = os.path.join(ss.paths["CHAT_FOLDER"], f"{CHAT_NAME}.md")
        saved_file = functions.save_chat_as_markdown(
            ss.chat_messages,
            ss.chat_started_at,
            chat_filepath
        )
                # Save structured data as well as the human-readable Markdown export.
        # JSON preserves each message's role and the assistant's reasoning.
        chat_data = {
            "started_at": ss.chat_started_at.isoformat()
                if ss.chat_started_at else None,
            "model": ss.get("chat_model", MODEL),
            "system_prompt": ss.get("chat_system_prompt", ""),
            "messages": ss.chat_messages,
        }

        with open(chat_json_path(CHAT_NAME), "w", encoding="utf-8") as f:
            json.dump(chat_data, f, ensure_ascii=False, indent=2)

        # functions.add_log("--- Chat saved successfully ---")
        st.toast("Chat saved!", icon="✅")

