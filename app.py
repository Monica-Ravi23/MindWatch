import gradio as gr
import joblib
from textblob import TextBlob

# Load model
model = joblib.load("models/model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")


def analyze(name, mood, text):
    if not name.strip() or not text.strip():
        return "⚠️ Please enter your name and thoughts."

    # Model prediction
    vec = vectorizer.transform([text])
    prediction = model.predict(vec)[0]

    # Confidence
    confidence = ""
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(vec)[0]
        confidence = f"{max(probs)*100:.2f}%"

    # Sentiment
    sentiment = TextBlob(text).sentiment.polarity

    if sentiment < -0.2:
        sentiment_label = "Negative"
    elif sentiment > 0.2:
        sentiment_label = "Positive"
    else:
        sentiment_label = "Neutral"

    # Personalized message
    response = f"""
👋 Hello {name}

💭 Your Current Mood: {mood}

🧠 Predicted Mental State: {prediction.upper()}
📊 Confidence: {confidence}
😊 Sentiment: {sentiment_label} ({round(sentiment, 2)})

💡 Insight:
Based on your text, it seems like you're experiencing **{prediction}**.
Try to take things step by step and be kind to yourself.

🌿 Suggested Tips:
• Take a short break or walk
• Talk to someone you trust
• Focus on one small task at a time

⚠️ Disclaimer:
This is an AI-based prototype and not a medical diagnosis tool.
"""

    return response


# Gradio UI
app = gr.Interface(
    fn=analyze,
    inputs=[
        gr.Textbox(label="Enter your name"),
        gr.Dropdown(
            ["Happy", "Calm", "Sad", "Anxious", "Stressed", "Overwhelmed", "Neutral"],
            label="Select your current mood"
        ),
        gr.Textbox(label="Write your thoughts", lines=5)
    ],
    outputs="text",
    title="🧠 MindWatch - Mental Wellness Insight Generator",
    description="AI-powered mental health signal detection using NLP (Kaggle dataset)"
)

app.launch()