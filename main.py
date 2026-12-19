from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
import re
from pydantic import BaseModel,Field
from tensorflow.keras.models import load_model
import pickle
from contextlib import asynccontextmanager
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse 
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
import numpy as np





"""
1. We are going to make some constraints like:
A. Model Path (BiGRU)
B. Tokenizer path
C. Max Sequence Length
D. Emotion Labels
E. Emotion emojis
"""

#A. Model Path(BiGRU)
model_path='Artifacts/BiGRU_Modle.keras'

#B. Tokenizer Path
tokenizer_path="Artifacts/tokenizer.pkl"

#C. MAx sequence length
max_sequence_length=50

#D. Emotion Labels
emotion_labels = ["sadness", "joy", "love", "anger", "fear", "surprise"]

#E. Emotion emojis
EMOTION_EMOJIS = {
    "sadness": "😢",
    "joy": "😄",
    "love": "❤️",
    "anger": "😠",
    "fear": "😨",
    "surprise": "😲",
}


"""
2. Preprocess the upcoming text

Cleans raw text so it matches the format used while training
a. convert the text to lowercase
b. remove apostrophes
c. remove special characters
d. remove extra space

"""

def preprocess_text(text: str)->str:
    text=text.lower()
    text=re.sub(r"'","",text)
    text=re.sub(r"[^a-z0-9\s]"," ",text )
    text=re.sub(r"\s+"," ",text).strip()
    return text

"""
3. request and response schema
a. text input
b. prediction response
c. health response

"""

class TextInput(BaseModel):
    text: str=Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The sentence to analyze"
        )


class PredictionResponse(BaseModel):
    text: str
    predicted_emotion: str
    confidence: float
    all_probabilities: dict[str,float]
    
class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


"""
4. model loading and lifespan management
load the model and tokenizer once the server starts up
"""
dl_model={}

@asynccontextmanager
async def lifespan(app:FastAPI):
    print("Loading the model and tokenizer...")
    dl_model['BiGRU'] =load_model(model_path)
    with open(tokenizer_path,"rb") as file:
        dl_model['Tokenizer']=pickle.load(file)
    print("Model are loaded successfully...")
    
    yield # pause,model is loaded and server is running and at this point model wait for request

    dl_model.clear()
    
app = FastAPI(lifespan=lifespan)
    
"""
5. mount the ststic files to FastApi app
a. enable cross origin resource sharing(CORS) to allow request from different origin
"""

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount('/static',StaticFiles(directory="static"),name="static")


"""
6. api endpoints
a.. server UI at homepage('/)
b. health check endpoint('/health)
c. predict emotion endpoint ('/predict)
"""

@app.get('/',include_in_schema=False)
def server_ui():
    return FileResponse('static/index.html')



@app.get('/health',response_model=HealthResponse)
def health_check():
    return HealthResponse(status="Server is running",model_loaded=bool(dl_model))


@app.post('/predict',response_model=PredictionResponse)
def predict_emotion(text_input:TextInput):
    
    
    BiGRU_model=dl_model.get("BiGRU")
    tokenizer_model=dl_model.get("Tokenizer")
        
    if BiGRU_model is None or tokenizer_model is None:
        raise HTTPException(status_code=503,detail="Model or tokenizer is not working")
    
    #1. cleans the input sentences
    cleaned_text=preprocess_text(text_input.text)
    
    #2. converts the words into numeric using tokenizer
    tokenized_text=tokenizer_model.texts_to_sequences([cleaned_text])
    #3. pad the sequence to ensure uniform length
    padded_sequence=pad_sequences(
        tokenized_text,
        maxlen=max_sequence_length,
        padding="post",
        truncating="post"
    )
    
    #4. run prediction using teh BiGRU model
    probabilities=BiGRU_model.predict(padded_sequence)[0]
    print("\nOriginal text:", text_input.text)
    print("Cleaned text:", cleaned_text)
    print("Tokenized text:", tokenized_text)
    print("Padded sequence:", padded_sequence)
    print("Probabilities:", probabilities)
    print("Predicted index:", np.argmax(probabilities))
    
    #5. return the top emotion and full probabilty breakdown
    top_emotion_index=int(np.argmax(probabilities))
    all_probabilities={
        label: float(prob) for prob,label in zip(probabilities,emotion_labels)
    }

    return PredictionResponse(
        text=text_input.text,
        predicted_emotion=emotion_labels[top_emotion_index],
        confidence=float(probabilities[top_emotion_index]),
        all_probabilities=all_probabilities
    )

