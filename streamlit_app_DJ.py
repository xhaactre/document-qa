import streamlit as st
from openai import OpenAI

# show title and description.
st.title("DUJUN's Document question answering")
st.write(
    "Upload a document below and ask a question about it – GPT will answer! "
    "To use this app, you need to provide an OpenAI API key, which you can get "
    "[here](https://platform.openai.com/account/api-keys). "
)

# ask user for their openai api key via `st.text_input`.
# alternatively, you can store the api key in `./.streamlit/secrets.toml` and access it
# via `st.secrets`, see https://docs.streamlit.io/develop/concepts/connections/secrets-management
openai_api_key = st.text_input("OpenAI API Key", type="password")
if not openai_api_key:
    st.info("Please add your OpenAI API key to continue.", icon="🗝️")
else:
    # create an openai client.
    client = OpenAI(api_key=openai_api_key)

    # let the user upload a file via `st.file_uploader`.
    uploaded_file = st.file_uploader(
        "Upload a document (.txt or .md)", type=("txt", "md")
    )

    # ask the user for a question via `st.text_area`.
    question = st.text_area(
        "Now ask a question about the document!",
        placeholder="Can you give me a short summary?",
        disabled=not uploaded_file,
    )

    # tiny helper: convert openai's streaming events into plain text chunks
    # so `st.write_stream(...)` can display them smoothly.
    def _events_to_text(stream_events):
        for chunk in stream_events:
            # each chunk has a "delta" with the next bit of text
            piece = getattr(chunk.choices[0].delta, "content", "")
            if piece:
                yield piece

    if uploaded_file and question:
        # process the uploaded file and question.
        # decode to text; replace bad bytes instead of crashing
        document = uploaded_file.read().decode("utf-8", errors="replace")

        # optional safety: cap extremely large files so the prompt stays reasonable
        MAX_CHARS = 20_000  # super simple guardrail; tweak as you like
        if len(document) > MAX_CHARS:
            st.warning(
                f"document is long ({len(document):,} chars). "
                f"truncating to first {MAX_CHARS:,} chars for a faster, cheaper answer."
            )
            document = document[:MAX_CHARS]

        messages = [
            {
                "role": "user",
                "content": f"Here's a document: {document}\n\n---\n\n{question}",
            }
        ]

        # generate an answer using the openai api.
        stream = client.chat.completions.create(
            model="gpt-3.5-turbo",  # keep your original model; change here if you want
            messages=messages,
            stream=True,
        )

        # stream the response to the app using `st.write_stream`.
        # pass our text-only generator so the ui prints actual words instead of raw events.
        st.write_stream(_events_to_text(stream))