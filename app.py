import joblib
import gradio as gr

vectorizer = joblib.load("vectorizer.pkl")
model = joblib.load("model.pkl")

def pridect(q):
  X_emb = vectorizer.transform([headline])
  pred = model.predict(X_emb)
  return pred

iface = gr.Interface(fn=pridect, inputs="text", outputs="text")
iface.launch(server_name="0.0.0.0")
