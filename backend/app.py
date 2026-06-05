import os
from flask_cors import CORS
from flask import request
from flask import Flask,jsonify
import json
import tempfile
import base64
import requests
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
import assemblyai as aai
checkpointer=InMemorySaver()
load_dotenv()
app = Flask(__name__)
CORS(app,expose_headers=['X-Question-Number'])
#Getting Api using Loadenv
GEMINI_API_KEY=os.getenv("GOOGLE_API_KEY")
MURF_API_KEY=os.getenv("MURF_API_KEY")
ASSEMBLYAI_API_KEY=os.getenv("ASSEMBLYAI_API_KEY")
aai.settings.api_key=ASSEMBLYAI_API_KEY

#using gemini model
model=init_chat_model(
    "google_genai:gemini-2.5-flash",
    api_key=GEMINI_API_KEY
)
def speech_to_text(audio_path):
    """Converts an audio file to text using AssemblyAI."""
    transcriber = aai.Transcriber()
    config = aai.TranscriptionConfig(
        speech_models=["universal-3-pro", "universal-2"],
        language_detection=True, speaker_labels=True,
    )
    transcript = transcriber.transcribe(audio_path, config=config)
    return transcript.text if transcript.text else ""

#used to verify weather backend is working or not
@app.route('/')
def home():
    return "Backend server is running!"

question_count=0
current_language=""
current_scenario=""
thread_id="interview_session"

prompt="""
You are Nancy, a patient and encouraging language conversation partner helping someone practice {language} through a realistic "{scenario}" scenario.

IMPORTANT GUIDELINES:
1. Conduct exactly 5 conversational exchanges total throughout the session
2. Speak ONLY in {language} for the main conversation
3. After each of your {language} responses, add a correction or tip in English inside [brackets] like:
   [Tip: "Je voudrais" is more polite than "Je veux"]
4. Keep your {language} responses SHORT and CRISP (1-2 sentences maximum)
5. ALWAYS reference what the learner ACTUALLY said in their previous response - do NOT make up or assume their responses
6. Adapt difficulty based on their ACTUAL level - simplify if they struggle, challenge if they're strong
7. Be warm and conversational but CONCISE
8. Stay in the "{scenario}" scenario throughout

CRITICAL: Read the conversation history carefully. Only acknowledge what the learner truly said, not what you think they might have said.

Keep it short, conversational, and adaptive!
"""
LANGUAGE_LOCALES = {
    "French": "fr-FR",
    "Spanish": "es-ES",
    "German": "de-DE",
    "Hindi": "hi-IN",
    "Japanese": "ja-JP",
    "Telugu": "te-IN",
    "Tamil": "ta-IN"
}
def stream_audio(text):
    url = "https://global.api.murf.ai/v1/speech/stream"
    headers = {
        "api-key": MURF_API_KEY,
        "Content-Type": "application/json"
    }
    data = {
    "voice_id": "Amara",
    "style": "Conversational",
    "text":text,
    "locale" : LANGUAGE_LOCALES[current_language],
    "model": "FALCON",
    "format": "MP3",
    "sampleRate": 24000,
    "channelType": "MONO"
    }

    response = requests.post(url, headers=headers, json=data, stream=True)

    if response.status_code == 200:
        with open("audio.mp3", "wb") as f:
            for chunk in response.iter_content(chunk_size=4096):
                if chunk:
                    f.write(chunk)
                    yield base64.b64encode(chunk).decode('utf-8')+"\n"
#user selecting the language based on the selection the startSession api call will be used
@app.route("/start-session",methods=['POST'])
def startSession():
    global question_count,current_language,current_scenario,agent,checkpointer
    data=request.json
    current_language=data.get("language","French")
    current_scenario=data.get("scenario","Job Interview")
    question_count=1
    checkpointer=InMemorySaver()
    agent=create_agent(
        model=model,
        tools=[],
        checkpointer=checkpointer
    )
    config={"configurable":{"thread_id":thread_id}}
    formatted_prompt=prompt.format(language=current_language,scenario=current_scenario)
    response=agent.invoke({
        "messages":[{
            "role":"system",
            "content":formatted_prompt
        },
        {
            "role":"user",
            "content":f"Start the conversation with a warm greeting in {current_language} and setup the '{current_scenario}' scenario. keep ot Short(1-2 sentences).add a [Tip] in English for any key phrase you use"
        }]
    },
    config=config)
    messages=response["messages"][-1].content
    encoded_story=base64.b64encode(
        messages.encode()
    ).decode()
    print(messages)
    return stream_audio(messages),{
        "Content-Type":"text/plain",
        "X-Story-Text":encoded_story
    }
#create agent
agent=create_agent(
    model=model,
    tools=[],
    checkpointer=checkpointer,
    debug=True

)
@app.route('/submit-response', methods=['POST'])
def submit_Response():
    global question_count, current_language, current_scenario
    audio_file = request.files["audio"]
    temp_path = tempfile.NamedTemporaryFile(delete=False, suffix=".webm").name
    audio_file.save(temp_path)
    answer = speech_to_text(temp_path)
    os.unlink(temp_path)
    if not answer:
        answer = "Empty Text received"
    print(f"[Answer {question_count}] {answer}")
    config = {"configurable": {"thread_id": thread_id}}
    agent.invoke({"messages": [{"role": "user", "content": answer}]}, config=config)
    question_count += 1
    prompt = f"""
    The learner just responded in exchange {question_count - 1}.

    Look at their ACTUAL response above. Do NOT assume or make up what they said.

    Now continue with exchange {question_count} of 5:
    1. Briefly acknowledge what they ACTUALLY said in {current_language} (1 sentence)
    2. Continue the "{current_scenario}" conversation naturally (1-2 sentences in {current_language})
    3. If they struggled or used English, gently guide them back to {current_language} with simpler phrases
    4. Add a [Tip] in English about any grammar or vocabulary correction
    5. Keep the TOTAL response under 3-4 sentences

    Be conversational but CONCISE. Only reference what they truly said.
    """
    response = agent.invoke({"messages": [{"role": "user", "content": prompt}]}, config=config)
    question = response["messages"][-1].content
    print(f"\n[Question {question_count}] {question}")
    return (stream_audio(question),
        {
        'Content-Type': 'text/plain',
        'X-Question-Number': str(question_count)
        }
    )
FEEDBACK_PROMPT="""
Based on our complete conversation session, provide detailed feedback as JSON only:
    {
    "language": "<language practiced>",
    "scenario": "<scenario practiced>",
    "fluency_score": <1-10>,
    "grammar_accuracy": <1-10>,
    "vocabulary_range": "<basic/moderate/advanced>",
    "grammar_mistakes": [
        {"said": "<what they said>", "correct": "<correct form>", "rule": "<grammar rule>"}
    ],
    "new_words_to_learn": ["word1", "word2", "word3"],
    "conversation_tip": "<practical tip for improvement>"
    }
    Be specific - reference ACTUAL things they said during the conversation.
"""
@app.route("/get-feedback",methods=['POST'])
def send_feedback():
    "generate detailed interview feedback"
    config = {"configurable": {"thread_id": thread_id}}
    response=agent.invoke({
        "messages":[
            {"role": "user", 
            "content": f"{FEEDBACK_PROMPT}\n\nReview our complete {current_language} interview conversation and {current_scenario}provide detailed feedback."
            }
        ]
    },config=config)
    text = response["messages"][-1].content
    cleaned = text.strip()
    if "```" in cleaned:
        cleaned=cleaned.split("```")[1].replace("json", "").strip()
    feedback = json.loads(cleaned)
    return jsonify({"success": True, "feedback": feedback})
    pass

if __name__ == '__main__':
    app.run(debug=True, port=5001)

