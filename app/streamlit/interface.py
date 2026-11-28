# import sys
# from pathlib import Path

# # ROOT_DIR = Path(__file__).resolve().parents[2]
# # if str(ROOT_DIR) not in sys.path:
# #     sys.path.insert(0, str(ROOT_DIR))


# from app.api.router import execute_question
# import streamlit as st

import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000/run"

st.set_page_config(page_title="Machine Translator", page_icon="🤖")
st.title("Machine Translator Bot")

if 'message_hs' not in st.session_state:
    st.session_state['message_hs'] = []


for message in st.session_state['message_hs']:
    with st.chat_message(message['role']):
        st.text(message['content'])


with st.sidebar:
    st.header("Settings")
# pressed = st.button("Translate")
# if pressed:
#     st.write("Heloo World")
with st.chat_message("user"):
    st.text("hello")

with st.chat_message("assistant"):
    st.text("hello there!")


user_inp = st.chat_input("Type here . . .")
max_iter = 2
if user_inp:
    st.session_state['message_hs'].append({"role":"user","content":user_inp})
    with st.chat_message("user"):
        st.text(user_inp)

    with st.spinner("Translating..."):
        res = requests.post(API_URL, json={"text": user_inp, "max_iterations": max_iter})
        res.raise_for_status()
        translation = res.json().get("translation", "No translation returned")

    st.session_state['message_hs'].append({"role": "assistant", "content": translation})
    with st.chat_message("assistant"):
        st.text(translation)
